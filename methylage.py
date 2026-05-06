#######
# SUMMARY OF KEY INFORMATION
#
# - Models:
#   This script supports training three different models on tabular data 
#   to predict chronological age: TabTransformer, FTTransformer, 
#   and NeuralNetwork.  
#   The NeuralNetwork can be made deep by customizing its "depth" parameter.  
#   The TabTransformer and FTTransformer models accept both continuous and 
#   categorical inputs, whereas the NeuralNetwork only uses continuous features.  
#   Input matrices may contain missing values. Details on how these are encoded 
#   are provided in the next section.
#
# - Missing Values and Categorical Data:
#   Missing values are handled through the following procedure:
#   * A new "flag" matrix is created with the same shape as the input matrix, 
#     where each element indicates whether the corresponding input value 
#     is missing (1) or not (0).  
#   * Missing values in the input matrix are then replaced with a constant 
#     specified by the "--na_mask" parameter.  
#   * Both the input matrix and the flag matrix are used as model inputs.  
#   By default, the input matrix is treated as **continuous data** whereas
#   the flag matrix is treated as **categorical data**, where each column 
#   represents a binary feature (True = missing, False = present).  
#   To instead treat the flag matrix as **continuous data**, use the "--nocategory" parameter.  
#   The NeuralNetwork model ignores categorical inputs, meaning it uses only the continuous 
#   data. When "--nocategory" is active, the flag matrix is concatenated to the continuous data
#   thus the network is trained on both input and flag matrix. If the "--nocategory" parameter
#   is not used the NeuralNetwork is trained only on the input matrix. 
#   However, both TabTransformer (TT) and FTTransformer (FTT) require at least one categorical 
#   feature. When "--nocategory" is used, an additional binary column is automatically created 
#   indicating whether each sample (row) contains any missing values (True/False).  
#   In summary, with "--nocategory", the input contains only one categorical feature.
#
# - Training / Test Data:
#   When loading training and test data:
#     * Duplicated samples (i.e., identical methylation profiles) 
#       are automatically removed.  
#     * Samples present in the test set are automatically excluded 
#       from the training set using sample IDs.  
#   Therefore, it is safe to include the same dataset in both training 
#   and test inputs: any overlapping samples will be filtered from the training data.
#
# - Patience Parameter:
#   If the "patience" parameter is not set, training runs for the full number 
#   of epochs, and the final model is selected as the one achieving the best 
#   validation performance across all epochs.  
#   This approach is generally preferable, since validation performance can 
#   occasionally improve after several stagnant epochs.
#
#
# THINGS TO CHECK / EXPLORE:
#
# - Effect of the "dim" Parameter:
#   The "dim" parameter is used by the TabTransformer and FTTransformer models.  
#   It is currently set to 4 by default, while the original implementations 
#   recommend 32. Increasing this dimension substantially raises the number of 
#   trainable parameters (up to tens of millions), potentially making the model 
#   (especially the TabTransformer) too large to fit in GPU memory.  
#   The specific parts of the architecture influenced by "dim" should be further 
#   investigated. GPU memory usage can be monitored via the "print_cuda_mem()" function.
#
# - Handling Missing Values:
#   Currently, missing values are replaced with 0 before training.  
#   Because a methylation value of 0 has biological meaning, it may be useful 
#   to test alternative replacement constants via the "--na_mask" parameter 
#   (default: 0.0).  
#   The next section elaborates on how to choose suitable constants for "--na_mask".
#
# - Standardization:
#   The TabTransformer model can internally standardize input data through the 
#   "continuous_mean_std" parameter. This feature is currently disabled 
#   (commented out); instead, standardization is applied externally for all models 
#   to ensure consistent preprocessing.  
#   In this implementation, means and standard deviations are computed from the 
#   training set (ignoring missing values), and standardization occurs **before** 
#   missing values are replaced with the constant specified by "--na_mask".  
#   Using internal standardization could inadvertently transform already replaced 
#   missing values, which is undesirable.  
#   By default, missing values replaced with 0.0 after standardization correspond 
#   to the column mean.  
#   It may be beneficial to experiment with alternative constants for "--na_mask" 
#   (ideally integers that cannot occur as valid standardized methylation values) 
#   to test model robustness.  
#   This choice is delicate, especially when a column has very low variance: 
#   the "StandardScaler" can produce extremely large (positive or negative) 
#   standardized values, complicating the selection of an appropriate replacement.
#
# - TabTransformer-Specific Parameters:
#   The "mlp_act" parameter is set so that the final layer uses a ReLU() activation, 
#   which prevents negative age predictions—appropriate for regression tasks.  
#   The same modification has been applied to the NeuralNetwork model.  
#   The FTTransformer currently lacks an equivalent activation option; 
#   it would be worth checking whether it can produce negative outputs and, 
#   if so, adding an "mlp_act" parameter for consistency (actually, it would
#   be just sufficient to add a ReLU() layer after the output layer)
#   Additionally, the role of the "mlp_hidden_mults" parameter in the 
#   TabTransformer remains unclear—it currently uses default hardcoded values.
#
# - Batch Size:
#   A batch size of 25 works for all models without exceeding GPU memory, 
#   but training can be slow. Testing larger batch sizes could accelerate 
#   training, provided that consistency is maintained across models 
#   for fair comparison.
#
# - Saved Model:
#   All parameters required to reuse a trained model on new data are stored 
#   in the `<out>_model.pth` file. This file should include everything needed 
#   to reload the model and generate predictions.  
#   However, this functionality has not yet been verified.  
#   It would be advisable to implement and test a dedicated script that 
#   loads a pre-trained model, applies it to a dataset, and outputs predictions.
#######

import argparse
import time
import sys

import torch
import copy
import random
import torch.nn    as nn
import torch.optim as optim
import pandas      as pd
import numpy       as np


from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from pickle import dump, load

from tab_transformer import TabTransformer
from ft_transformer import FTTransformer

# -----------------------
# Global parameters
# -----------------------
ARGS          = None    # Global variable to quickly access all parsed parameters
SEED          = 42      # Random seed for reproducibility
NA_MASK       = 0.0     # Missing values are set by default to NA_MASK

# -----------------------
# Data parameters
# -----------------------
VAL_PERC      = 0.2     # Fraction of training samples reserved for validation
DUP_FACTOR    = 0       # Number of times each sample is duplicated during training
NA_PERC       = 0.0     # Fraction of artificial missing values introduced in duplicated samples

# -----------------------
# Training parameters
# -----------------------
LEARNING_RATE = 0.001   # Learning rate for the optimizer
BATCH_SIZE    = 25      # Number of samples per training batch
EPOCHS        = 1000    # Maximum number of training epochs

# -----------------------
# Model parameters
# -----------------------
MODEL_TYPE    = "TT"    # Model type:  "TT" or "FTT" or "NN"
DIM           = 4       # Embedding dimension (??) for transformer/feature embeddings (NEEDS TO BE CHECKED)
HEADS         = 4       # Number of attention heads in the transformer
DEPTH         = 4       # Network depth
ATTN_DROPOUT  = 0.1     # Post-attention dropout rate
FF_DROPOUT    = 0.1     # Feed-forward layer dropout rate
HIDDEN_LAYER  = 512     # Neural Network hidden layer size


def CORR(pred, orig) -> float:
    if len(pred) < 2:
        return float("nan")
    c = np.corrcoef(pred, orig)
    return float(c[0, 1])


def RMSE(pred, orig) -> float:
    return np.sqrt(np.mean((pred - orig) ** 2))


def MAE(pred, orig) -> float:
    return np.mean(np.abs(pred - orig))

def compute_metrics(pred,true):
        mae  = MAE(pred,true)
        rmse = RMSE(pred,true)
        corr = CORR(pred,true)
        return mae,rmse,corr

def read_csv(filename: str):
        mth = pd.read_csv(filename, index_col=0,header=0).astype(float)
        if not mth.index.is_unique:
                raise ValueError("CpG row names must be unique in csv",filename)
        #
        if not "age" in mth.index:
                raise ValueError("The age row does not exists in",filename)
        #
        age = mth.loc["age",].astype(float).to_numpy()
        mth.drop("age",inplace = True)
        mth = mth.T
        #
        return mth,age

def save_csv(smp,true,pred,out):
        res      = np.column_stack((smp,true,pred))
        res      = pd.DataFrame(res)
        res.columns = ["SampleID","TrueAge","PredAge"]
        res.to_csv(out,index=False)

def read_datasets(filename_list):
        mth = []
        age = []
        for filename in filename_list:
                mth_tmp,age_tmp = read_csv(filename)
                if len(mth) == 0:
                        mth = mth_tmp
                        age = age_tmp
                        cpg = mth.columns.astype(str).to_list()
                else:
                        mth_tmp = rearrange_cols(mth_tmp,cpg)
                        mth     = pd.concat([mth,mth_tmp]) 
                        age     = np.concatenate((age, age_tmp))
        return mth,age

def remove_duplicates(mth,age):
        msk = mth.duplicated(keep='first')
        mth = mth[~msk]
        age = age[~msk]
        return mth,age

def remove_ids(mth,age,ids):
        msk = [x not in ids for x in mth.index]
        mth = mth[msk]
        age = age[msk]
        return mth,age
        

def rearrange_cols(mth,cpgs):
        mth_cpgs = mth.columns.astype(str).to_list()
        tmp      = [cpg for cpg in cpgs if cpg in mth_cpgs]
        if len(cpgs) != len(mth_cpgs) or tmp != cpgs:
                raise ValueError("Column names in the input matrix differ from the input list")
        return mth.loc[:,cpgs]
        

# Encode missing values in a 0/1 matrix and returns one continuous
# and one categorical matrix.
# mth_con : pd.DataFrame
#        Continuous version of the matrix where missing values are set to 0.
#        If ARGS.nocategory is True, missing value indicators are concatenated as extra columns.
# mth_cat : pd.DataFrame
#        Categorical missing-value indicators. By default, 1 if missing, 0 otherwise.
#        If ARGS.nocategory is True, only a single column indicates whether the row contains any missing values.
def encode_nas(mth):
        nan_msk = ~np.isfinite(mth)                      # True for NA/NaN/Inf
        mth_cat = nan_msk.astype(int).add_suffix('_NA')  # 1 if missing, 0 otherwise
        mth_con = mth.copy().astype(np.float32)          # Make a copy of the input matrix
        mth_con[nan_msk] = ARGS.na_mask                  # NA/NaN/Inf set to na_mask value
        if ARGS.nocategory:
                mth_con = pd.concat([mth_con,mth_cat],axis=1)
                mth_cat = pd.DataFrame(nan_msk.any(axis=1).astype(int),columns=["NA"])
        return mth_con,mth_cat


# Encode missing values and standardize continuous values.
def encode(mth,age,scaler):
        # Standardize the data (ignores NaNs)
        mth = pd.DataFrame(scaler.transform(mth),index=mth.index,columns=mth.columns)
        # Encode missing values
        mth_con, mth_cat = encode_nas(mth) 
        # Convert to PyTorch tensors
        mth_con  = torch.from_numpy(mth_con.to_numpy()).float()
        mth_cat  = torch.from_numpy(mth_cat.to_numpy()).int()
        age      = torch.from_numpy(age).float()
        return mth_con,mth_cat,age

def loader(mth_cat,mth_con,age,smp,shuffle=False):
        dataset = CustomDataset(mth_cat,mth_con,age,smp)
        if shuffle:
                gen = torch.Generator()
                gen.manual_seed(ARGS.seed)  # fixed seed for reproducibility
                return DataLoader(dataset,batch_size=ARGS.batch_size,shuffle=True,generator=gen)
        else:
                return DataLoader(dataset,batch_size=ARGS.batch_size,shuffle=False)

# Duplicate training samples and introduces in each duplicated sample na_perc
# random missing values 
def duplicate_with_nas(mth,age,smp,dup_factor,na_perc):
        random.seed(ARGS.seed) 
        new_mth = mth 
        new_age = age 
        new_smp = smp.copy()
        for i in range(dup_factor):
                tmp_mth = []
                for _, row in mth.iterrows():
                        new_row = row.copy()
                        for j in range(len(new_row)):
                                if random.uniform(0, 1) <= na_perc:
                                        new_row[j] = np.nan
                        tmp_mth.append(new_row)
                new_mth = pd.concat([new_mth, pd.DataFrame(tmp_mth)], ignore_index=True)
                new_age = np.concatenate((new_age,age))
                new_smp.extend([f"{s}_{i}" for s in smp])
        return new_mth,new_age,new_smp



def model_eval(model,data_loader,criterion=None):
        model.eval()
        running_loss = 0.0
        pred         = []
        true         = []
        smp          = []

        with torch.no_grad():
                for cat_batch, con_batch, age_batch, smp_batch in data_loader:
                        age_pred = model(cat_batch.to(ARGS.device),con_batch.to(ARGS.device)).squeeze(1)
                        if criterion is not None:
                                loss          = criterion(age_pred,age_batch.to(ARGS.device))
                                running_loss += loss.item() * cat_batch.size(0)
                        pred.extend(age_pred.cpu().numpy())
                        true.extend(age_batch.cpu().numpy())
                        smp.extend(smp_batch)

                pred = np.array(pred)
                true = np.array(true)
                if criterion is not None:
                        loss = running_loss / len(data_loader.dataset)
        if criterion is not None:
                return loss,pred,true,smp
        else:
                return pred,true,smp

def model_train(model,data_loader,criterion,optimizer):
        _ = model.train()
        running_loss = 0.0
        pred         = []
        true         = []
        
        for cat_batch, con_batch, age_batch, _ in data_loader:
                optimizer.zero_grad()
                #print_cuda_mem()
                age_pred      = model(cat_batch.to(ARGS.device),con_batch.to(ARGS.device)).squeeze(1)
                #print_cuda_mem()
                loss          = criterion(age_pred,age_batch.to(ARGS.device))
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * cat_batch.size(0)
                pred.extend(age_pred.cpu().detach().numpy())
                true.extend(age_batch.cpu().numpy())
                
        pred = np.array(pred)
        true = np.array(true)
        loss = running_loss / len(data_loader.dataset)
        
        return loss,pred,true

def run_training(model,train_loader,val_loader,test_loader,verbose=True):
        if verbose:
                print(f'[INFO] Starting training at {time.strftime("%D %T", time.localtime())}\n')
                start_time = time.time()

        criterion = nn.L1Loss()
        #criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=ARGS.learning_rate)

        # Early stopping parameters
        best_val_loss     = float("inf")
        best_model_wts    = None
        epochs_no_improve = 0
        best_epoch        = 0

        for epoch in range(1,ARGS.epochs+1,1):
                # Training
                train_loss, train_pred, train_true = model_train(model,train_loader,criterion,optimizer)

                # Validation
                val_loss, val_pred, val_true, _    = model_eval(model,val_loader,criterion) 

                # Early stopping check
                if val_loss < best_val_loss:
                        best_val_loss     = val_loss
                        best_model_wts    = copy.deepcopy(model.state_dict())
                        epochs_no_improve = 0
                        best_epoch        = epoch
                else:
                        epochs_no_improve += 1

                if epochs_no_improve >= ARGS.patience:
                        if verbose: print("\n[INFO] Early stopping triggered")
                        break

                if verbose and (epoch % 10 == 0 or epoch == ARGS.epochs or epoch == 1):
                        test_loss, test_pred, test_true, _ = model_eval(model,test_loader,criterion)

                        train_mae,train_rmse,train_corr = compute_metrics(train_pred,train_true)
                        val_mae,val_rmse,val_corr       = compute_metrics(val_pred,val_true)
                        test_mae,test_rmse,test_corr    = compute_metrics(test_pred,test_true)

                        print(f'  Epoch {epoch:4d}/{ARGS.epochs} | ',end="")
                        print(f'Train Loss: {train_loss:5.2f} MAE: {train_mae:5.2f} CORR: {train_corr: 5.2f} RMSE: {train_rmse:5.2f} | ',end="")
                        print(f'Val Loss: {val_loss:5.2f} MAE: {val_mae:5.2f} CORR: {val_corr: 5.2f} RMSE: {val_rmse:5.2f} | ',end="")
                        print(f'Test Loss: {test_loss:5.2f} MAE: {test_mae:5.2f} CORR: {test_corr: 5.2f} RMSE: {test_rmse:5.2f}')
                        sys.stdout.flush()

        # Restoring the best model
        if best_model_wts is not None:
                modelsave = copy.deepcopy(model.state_dict())
                model.load_state_dict(best_model_wts)
                if verbose: print(f"[INFO] Best model restored with val_loss={best_val_loss:.4f} at epoch {best_epoch}")

        if verbose:
                end_time = time.time()
                print(f'\n[INFO] Training ended at {time.strftime("%D %T", time.localtime())}. Total time: {(end_time - start_time) / 60:.2f} mins')
        return model
                                
def print_cuda_mem():
        if ARGS.device == torch.device("cuda"):
                print(f"[INFO] GPU Total memory: {torch.cuda.get_device_properties(ARGS.device).total_memory / 1024**3:.2f} ",end="")
                print(f"GB Allocated memory: {torch.cuda.memory_allocated(ARGS.device) / 1024**3:.2f} ",end="")
                print(f"GB Reserved memory: {torch.cuda.memory_reserved(ARGS.device) / 1024**3:.2f} GB")

class CustomDataset(Dataset):
        def __init__(self,cat,con,age,smp):
                self.cat = cat # categorical data
                self.con = con # continuous data
                self.age = age # sample age
                self.smp = smp # sample name

        def __len__(self):
                return len(self.cat)

        def __getitem__(self,idx):
                return self.cat[idx], self.con[idx], self.age[idx], self.smp[idx]


def setup_train_val_test(train,test,verbose=True):
        # Setting up training set
        train_mth,train_age = read_datasets(train)
        train_mth,train_age = remove_duplicates(train_mth,train_age)
        train_cpg           = train_mth.columns.astype(str).to_list()

        # Setting up test set
        test_mth,test_age   = read_datasets(test)
        test_mth,test_age   = remove_duplicates(test_mth,test_age)
        test_mth            = rearrange_cols(test_mth,train_cpg)

        # Remove training samples that appear in the test set
        train_mth,train_age = remove_ids(train_mth,train_age,test_mth.index)

        # Split training set into train and validation sets
        train_mth, val_mth, train_age, val_age = train_test_split(train_mth,train_age,test_size=ARGS.val_perc,random_state=ARGS.seed)

        # Save sample ids from training, validation and test sets
        train_smp = train_mth.index.astype(str).to_list()
        val_smp   = val_mth.index.astype(str).to_list()
        test_smp  = test_mth.index.astype(str).to_list()

        # Duplicate training samples by inserting artificial missing values
        if ARGS.dup_factor > 0 and ARGS.na_perc > 0:
                if verbose:
                        print(f"[INFO] Augmenting training set with duplication factor = {ARGS.dup_factor} and percentage of artificial NAs = {ARGS.na_perc}")
                train_mth, train_age, train_smp = duplicate_with_nas(train_mth,train_age,train_smp,ARGS.dup_factor,ARGS.na_perc)

        if verbose:
                # Compute NAs statistics over the three datasets
                train_nas = train_mth.isna().sum(axis=1).sum()
                val_nas   = val_mth.isna().sum(axis=1).sum()
                test_nas  = test_mth.isna().sum(axis=1).sum()
                train_tot = train_mth.size
                val_tot   = val_mth.size
                test_tot  = test_mth.size

                print(f"[INFO] Train set. Samples: {train_mth.shape[0]}  CpGs: {train_mth.shape[1]}  NAs: {train_nas} ({train_nas/train_tot:.2%})  #Datasets: {len(train)}")
                print(f"[INFO] Val   set. Samples: {val_mth.shape[0]}  CpGs: {val_mth.shape[1]}  NAs: {val_nas} ({val_nas/val_tot:.2%})  #Datasets: {len(train)}")
                print(f"[INFO] Test  set. Samples: {test_mth.shape[0]}  CpGs: {test_mth.shape[1]}  NAs: {test_nas} ({test_nas/test_tot:.2%})  #Datasets: {len(test)}")
                print(f"[INFO] NaN values masked with {ARGS.na_mask}")

        # Learning mean and standard deviation from the training set (NaNs are ignored)
        scaler = StandardScaler()
        scaler.fit(train_mth)

        # Encoding missing values and scaling (returns tensors)
        train_con,train_cat,train_age = encode(train_mth,train_age,scaler)
        val_con,val_cat,val_age       = encode(val_mth,val_age,scaler)
        test_con,test_cat,test_age    = encode(test_mth,test_age,scaler)

        # Dataset loader
        train_loader = loader(train_cat,train_con,train_age,train_smp,shuffle=True)
        val_loader   = loader(val_cat,val_con,val_age,val_smp)
        test_loader  = loader(test_cat,test_con,test_age,test_smp)

        return train_loader, val_loader, test_loader, train_cpg, scaler


def do_type(x):
    try:
        x = float(x)
    except ValueError:
        raise argparse.ArgumentTypeError("--dropout must be a number")
    if not (0 <= x < 1):
        raise argparse.ArgumentTypeError("--dropout must be in [0, 1)")
    return x

def vp_type(x):
    try:
        x = float(x)
    except ValueError:
        raise argparse.ArgumentTypeError("--val_fract must be a number")
    if not (0 < x < 1):
        raise argparse.ArgumentTypeError("--val_fract must be in (0, 1)")
    return x

def lr_type(x):
    try:
        x = float(x)
    except ValueError:
        raise argparse.ArgumentTypeError("--learning_rate must be a number")
    if not (0 < x <= 1):
        raise argparse.ArgumentTypeError("--learning_rate must be in (0, 1]")
    return x

def setup_args(verbose=True):
        parser = argparse.ArgumentParser(description="MethylAge model trainer")

        parser.add_argument(
                "--train",
                type     = str,
                nargs    = "+",
                required = True,
                help     = "Train data"
        )

        parser.add_argument(
                "--test",
                type     = str,
                nargs    = "+",
                required = True,
                help     = "Test data"
        )

        parser.add_argument(
                "--out",
                type     = str,
                required = True,
                help     = "Output filenam"
        )

        # Global parameters
        parser.add_argument("--seed",          type = int,     default = SEED,          metavar=str(SEED))
        parser.add_argument("--na_mask",       type = float,   default = NA_MASK,       metavar=str(NA_MASK))
        # Data parameters
        parser.add_argument("--val_perc",      type = vp_type, default = VAL_PERC,      metavar=str(VAL_PERC))
        parser.add_argument("--dup_factor",    type = int,     default = DUP_FACTOR,    metavar=str(DUP_FACTOR))
        parser.add_argument("--na_perc",       type = float,   default = NA_PERC,       metavar=str(NA_PERC))
        parser.add_argument("--nocategory",    action="store_true",  help="Disable category mode")
        # Training parameters
        parser.add_argument("--device",        type = str,     default = None,          choices=["cpu","cuda"])
        parser.add_argument("--learning_rate", type = lr_type, default = LEARNING_RATE, metavar=str(LEARNING_RATE))
        parser.add_argument("--batch_size",    type = int,     default = BATCH_SIZE,    metavar=str(BATCH_SIZE))
        parser.add_argument("--epochs",        type = int,     default = EPOCHS,        metavar=str(EPOCHS))
        parser.add_argument("--patience",      type = int,     default = None)
        # Model parameters
        parser.add_argument("--model_type",    type = str,     default = MODEL_TYPE,    choices=["TT", "FTT", "NN"])
        parser.add_argument("--dim",           type = int,     default = DIM,           metavar=str(DIM))        
        parser.add_argument("--heads",         type = int,     default = HEADS,         metavar=str(HEADS))
        parser.add_argument("--depth",         type = int,     default = DEPTH,         metavar=str(DEPTH))
        parser.add_argument("--attn_dropout",  type = do_type, default = ATTN_DROPOUT,  metavar=str(ATTN_DROPOUT))
        parser.add_argument("--ff_dropout",    type = do_type, default = FF_DROPOUT,    metavar=str(FF_DROPOUT))
        parser.add_argument("--hidden_layer",  type = int,     default = HIDDEN_LAYER,  metavar=str(HIDDEN_LAYER))


        args = parser.parse_args()
        
        if(args.device is None):
                args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
                args.device = torch.device(args.device)
        
        if not torch.cuda.is_available() and args.device != "cpu" and verbose:
                print("[WARN] CUDA not available, using CPU instead.")
        elif verbose:
                print(f"[INFO] Using device: {args.device}")

        if args.patience is None or args.patience > args.epochs:
                args.patience = args.epochs

        return args

def setup_model(model_type,train_loader,verbose=True):
        cat, con, _ , _ = next(iter(train_loader))
        num_cat = len(cat[0])
        num_con = len(con[0])

        if model_type == "TT":
                model = TabTransformer(
                        categories       = (2,)*num_cat,      # tuple containing the number of unique values within each category
                        num_continuous   = num_con,           # number of continuous values
                        dim              = ARGS.dim,          # dimension, paper set at 32
                        dim_out          = 1,                 # binary prediction, but could be anything
                        depth            = ARGS.depth,        # depth, paper recommended 6
                        heads            = ARGS.heads,        # heads, paper recommends 8
                        attn_dropout     = ARGS.attn_dropout, # post-attention dropout
                        ff_dropout       = ARGS.ff_dropout,   # feed forward dropout
                        mlp_hidden_mults = (4, 2),            # relative multiples of each hidden dimension of the last mlp to logits
                        mlp_act          = nn.ReLU(),         # activation for final mlp, defaults to relu, but could be anything else (selu etc)
                        #continuous_mean_std = cont_mean_std  # (optional) - normalize the continuous values before layer norm (Note: Continuous values are standardized)
                ).to(ARGS.device)
                num_of_params = sum(p.numel() for p in model.parameters())
                model_name    = "TabTransformer"
        elif model_type == "FTT":
                model = FTTransformer(
                        categories       = (2,)*num_cat,      # tuple containing the number of unique values within each category
                        num_continuous   = num_con,           # number of continuous values
                        dim              = ARGS.dim,          # dimension, paper set at 32
                        dim_out          = 1,                 # binary prediction, but could be anything
                        depth            = ARGS.depth,        # depth, paper recommended 6
                        heads            = ARGS.heads,        # heads, paper recommends 8
                        attn_dropout     = ARGS.attn_dropout, # post-attention dropout
                        ff_dropout       = ARGS.ff_dropout    # feed forward dropout
                ).to(ARGS.device)
                num_of_params = sum(p.numel() for p in model.parameters())
                model_name    = "FTTransformer"                
        elif model_type == "NN":
                model = NeuralNetwork(
                        num_features   = num_con,           # the Neural Netowrk is trained only on continuous values
                        hidden_layer   = ARGS.hidden_layer, # all layers have the same hidden layer size
                        depth          = ARGS.depth,        # depth, shallow network if depth = 1 
                        dropout        = ARGS.ff_dropout    # feed forward dropout used in each layer
                ).to(ARGS.device)
                num_of_params = sum(p.numel() for p in model.parameters())
                model_name    = "NeuralNetwork"
        else:
               raise ValueError("The model_type parameter can be only TT,FTT or NN")

        if verbose:
                if model_type == "NN":
                        print(f'[INFO] Model Type: {model_name} #Params: {num_of_params} Categories: {not ARGS.nocategory} #Feat: {num_con}')
                        print(f'[INFO] Dropout: {ARGS.ff_dropout} Hidden Layer: {ARGS.hidden_layer} Depth: {ARGS.depth}')
                else:
                        print(f'[INFO] Model Type: {model_name} #Params: {num_of_params} Categories: {not ARGS.nocategory} #Cnt feat: {num_con} #Cat feat: {num_cat}')
                        print(f'[INFO] PostAttn-dropout: {ARGS.attn_dropout} FeedForward-dropout: {ARGS.ff_dropout} Dim: {ARGS.dim} Heads: {ARGS.heads} Depth: {ARGS.depth}')
                print(f'[INFO] Learning Rate: {ARGS.learning_rate} Epochs: {ARGS.epochs} Batch Size: {ARGS.batch_size} Patience: {ARGS.patience}')
                print_cuda_mem()

        return model


def save_model(model,scaler,cpgs,train_loader,val_loader,test_loader,verbose=True):
        cat, con, _ , _ = next(iter(train_loader)) 
        num_cat = len(cat[0])   
        num_con = len(con[0])  

        bundle = {
                "model_class": ARGS.model_type,   # Model Name
                "model_params": {                 # Info to reconstruct the model
                        "categories"      : num_cat,
                        "num_continuous"  : num_con,
                        "dim"             : ARGS.dim,
                        "depth"           : ARGS.depth,
                        "heads"           : ARGS.heads,
                        "attn_dropout"    : ARGS.attn_dropout,
                        "ff_dropout"      : ARGS.ff_dropout
                },
                "model_state"             : model.state_dict(),  # Model weights
                "scaler"                  : scaler,              # Fitted scaler
                "cpgs"                    : cpgs,                # CpG feature identifiers
                "na_mask"                 : ARGS.na_mask         # Constant value used to mask NAs
        }

        # To load the model:
        # bundle = torch.load("<out>_model.pth")

        train_pred, train_true, train_smp = model_eval(model,train_loader)
        val_pred,   val_true,   val_smp   = model_eval(model,val_loader)
        test_pred,  test_true,  test_smp  = model_eval(model,test_loader)

        train_mae,train_rmse,train_corr = compute_metrics(train_pred,train_true)
        val_mae,val_rmse,val_corr       = compute_metrics(val_pred,val_true)
        test_mae,test_rmse,test_corr    = compute_metrics(test_pred,test_true)

        out = ARGS.out
        save_csv(train_smp,train_true,train_pred,f"{out}_train.csv")
        save_csv(val_smp,val_true,val_pred,f"{out}_val.csv")
        save_csv(test_smp,test_true,test_pred,f"{out}_test.csv")
        torch.save(bundle, f"{out}_model.pth")
        
        if verbose:
                print(f'[INFO] Age predictions for the training samples saved on {out}_train.csv')
                print(f'[INFO] Age predictions for the validation samples saved on {out}_val.csv')
                print(f'[INFO] Age predictions for the test samples saved on {out}_test.csv')
                print(f'[INFO] Trained model saved on {out}_model.pth')

                print("\nFINAL STATISTICS")
                print(f'Train MAE: {train_mae:5.2f} CORR: {train_corr: 5.2f} RMSE: {train_rmse:5.2f}')
                print(f'Val   MAE: {val_mae:5.2f} CORR: {val_corr: 5.2f} RMSE: {val_rmse:5.2f}')
                print(f'Test  MAE: {test_mae:5.2f} CORR: {test_corr: 5.2f} RMSE: {test_rmse:5.2f}')


# A simple feedforward fully connected neural network for regression tasks.
# This network operates only on continuous features (x_con). 
# The x_cat input argument is included for API consistency with 
# TabTransformer and FTTransformer models but is ignored during forward propagation.
class NeuralNetwork(nn.Module):
        def __init__(self, num_features, hidden_layer, depth, dropout=0.1):
                super(NeuralNetwork, self).__init__()
        
                layers = []
                # Input layer
                layers.append(nn.Linear(num_features, hidden_layer))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout))
        
                # Hidden layers
                for _ in range(depth - 1):
                        layers.append(nn.Linear(hidden_layer, hidden_layer))
                        layers.append(nn.ReLU())
                        layers.append(nn.Dropout(dropout))
        
                # Output layer
                layers.append(nn.Linear(hidden_layer, 1))
                layers.append(nn.ReLU())  # Ensure non-negative output
        
                self.model = nn.Sequential(*layers)

        # x_cat is ignored
        def forward(self, x_cat, x_con):
                return self.model(x_con)
        

############################### 
##             MAIN          ##
###############################


# SETUP TRAINING AND MODEL PARAMETERS
# 'ARGS' is a global object containing all command-line parameters.
ARGS = setup_args() 
       
# PREPARE TRAINING, VALIDATION, AND TEST DATA
train_loader, val_loader, test_loader, train_cpg, train_scaler = setup_train_val_test(ARGS.train,ARGS.test)

# INITIALIZE THE MODEL
model = setup_model(ARGS.model_type,train_loader)
        
# TRAIN THE MODEL
model = run_training(model,train_loader,val_loader,test_loader)

# SAVE THE TRAINED MODEL AND RELATED ARTIFACTS
save_model(model,train_scaler,train_cpg,train_loader,val_loader,test_loader)
