#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Must be available (same modules used during training)
from tab_transformer import TabTransformer
from ft_transformer import FTTransformer


# ---------- Metrics ----------
def CORR(pred, orig) -> float:
    if len(pred) < 2:
        return float("nan")
    c = np.corrcoef(pred, orig)
    return float(c[0, 1])


def RMSE(pred, orig) -> float:
    return float(np.sqrt(np.mean((pred - orig) ** 2)))


def MAE(pred, orig) -> float:
    return float(np.mean(np.abs(pred - orig)))


def compute_metrics(pred, true):
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    return MAE(pred, true), RMSE(pred, true), CORR(pred, true)


# ---------- Simple dataset ----------
class CustomDataset(Dataset):
    def __init__(self, cat, con, age, smp):
        self.cat = cat
        self.con = con
        self.age = age
        self.smp = smp

    def __len__(self):
        return len(self.cat)

    def __getitem__(self, idx):
        return self.cat[idx], self.con[idx], self.age[idx], self.smp[idx]


# ---------- NN model (x_cat ignored) ----------
class NeuralNetwork(nn.Module):
    def __init__(self, num_features, hidden_layer, depth, dropout=0.1):
        super().__init__()
        layers = []
        layers.append(nn.Linear(num_features, hidden_layer))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        for _ in range(depth - 1):
            layers.append(nn.Linear(hidden_layer, hidden_layer))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_layer, 1))
        layers.append(nn.ReLU())
        self.model = nn.Sequential(*layers)

    def forward(self, x_cat, x_con):
        return self.model(x_con)


# ---------- I/O helpers ----------
def read_csv(filename: str) -> Tuple[pd.DataFrame, np.ndarray]:
    mth = pd.read_csv(filename, index_col=0, header=0).astype(float)
    if not mth.index.is_unique:
        raise ValueError("CpG row names must be unique in csv", filename)
    if "age" not in mth.index:
        raise ValueError("The 'age' row is missing in", filename)
    age = mth.loc["age", :].astype(float).to_numpy()
    mth = mth.drop(index="age").T
    return mth, age


def rearrange_cols(mth: pd.DataFrame, cpgs: List[str]) -> pd.DataFrame:
    mth_cpgs = mth.columns.astype(str).to_list()
    tmp = [c for c in cpgs if c in mth_cpgs]
    if len(cpgs) != len(mth_cpgs) or tmp != cpgs:
        raise ValueError(
            "Column names/order in the input matrix differ from the training CpG list"
        )
    return mth.loc[:, cpgs]


def save_csv(smp, true, pred, out_path: str):
    df = pd.DataFrame({"SampleID": smp, "TrueAge": true, "PredAge": pred})
    df.to_csv(out_path, index=False)


# ---------- Encoding (mirrors trainer logic) ----------
def encode_nas(mth_df: pd.DataFrame, na_mask_value: float, nocategory: bool):
    nan_msk = ~np.isfinite(mth_df)  # True for NA/NaN/Inf
    mth_cat = nan_msk.astype(int).add_suffix("_NA")  # 1 if missing, 0 otherwise
    mth_con = mth_df.copy().astype(np.float32)
    mth_con[nan_msk] = na_mask_value
    if nocategory:
        # concat flags into continuous; categorical reduces to one col "row has any NA"
        mth_con = pd.concat([mth_con, mth_cat], axis=1)
        mth_cat = pd.DataFrame(nan_msk.any(axis=1).astype(int), columns=["NA"])
    return mth_con, mth_cat


def encode_with_scaler(
    mth: pd.DataFrame, age: np.ndarray, scaler, na_mask_value: float, nocategory: bool
):
    mth_std = pd.DataFrame(scaler.transform(mth), index=mth.index, columns=mth.columns)
    mth_con, mth_cat = encode_nas(mth_std, na_mask_value, nocategory)
    x_con = torch.from_numpy(mth_con.to_numpy()).float()
    x_cat = torch.from_numpy(mth_cat.to_numpy()).int()
    y = torch.from_numpy(age.astype(np.float32)).float()
    return x_con, x_cat, y


# ---------- Model reconstruction ----------
def infer_nocategory(model_class: str, model_params: dict, cpgs: List[str]) -> bool:
    num_cat = int(model_params["categories"])
    num_con = int(model_params["num_continuous"])
    n_cpg = len(cpgs)
    if model_class in ("TT", "FTT"):
        return num_cat == 1
    elif model_class == "NN":
        return num_con > n_cpg
    else:
        raise ValueError("Unknown model_class in checkpoint:", model_class)


def build_model_from_bundle(bundle, device):
    mc = bundle["model_class"]
    mp = bundle["model_params"]
    st = bundle["model_state"]
    cpgs = bundle["cpgs"]

    # infer nocategory
    noc = infer_nocategory(mc, mp, cpgs)

    if mc == "TT":
        model = TabTransformer(
            categories=(2,) * int(mp["categories"]),
            num_continuous=int(mp["num_continuous"]),
            dim=int(mp["dim"]),
            dim_out=1,
            depth=int(mp["depth"]),
            heads=int(mp["heads"]),
            attn_dropout=float(mp["attn_dropout"]),
            ff_dropout=float(mp["ff_dropout"]),
            mlp_hidden_mults=(4, 2),
            mlp_act=nn.ReLU(),
        ).to(device)

    elif mc == "FTT":
        model = FTTransformer(
            categories=(2,) * int(mp["categories"]),
            num_continuous=int(mp["num_continuous"]),
            dim=int(mp["dim"]),
            dim_out=1,
            depth=int(mp["depth"]),
            heads=int(mp["heads"]),
            attn_dropout=float(mp["attn_dropout"]),
            ff_dropout=float(mp["ff_dropout"]),
        ).to(device)

    elif mc == "NN":
        # infer hidden_layer from first Linear layer in state_dict
        first_linear_w = None
        for k, v in st.items():
            if k.endswith(".0.weight") or k == "model.0.weight":
                first_linear_w = v
                break
        if first_linear_w is None:
            for k, v in st.items():
                if k.endswith("weight") and len(v.shape) == 2:
                    first_linear_w = v
                    break
        if first_linear_w is None:
            raise RuntimeError("Cannot infer NN hidden_layer size from state_dict")

        hidden_layer = int(first_linear_w.shape[0])
        model = NeuralNetwork(
            num_features=int(mp["num_continuous"]),
            hidden_layer=hidden_layer,
            depth=int(mp["depth"]),
            dropout=float(mp["ff_dropout"]),
        ).to(device)

    else:
        raise ValueError(f"Unsupported model_class: {mc}")

    model.load_state_dict(st, strict=True)
    model.eval()
    return model, noc


# ---------- Prediction ----------
@torch.no_grad()
def predict(model, loader, device):
    preds, trues, smps = [], [], []
    for x_cat, x_con, y, smp in loader:
        out = model(x_cat.to(device), x_con.to(device)).squeeze(1)
        preds.extend(out.cpu().numpy().tolist())
        trues.extend(y.cpu().numpy().tolist())
        smps.extend(smp)
    return np.array(preds, dtype=float), np.array(trues, dtype=float), smps


# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser(
        description="Load a saved methylation-age model and run predictions (no masking)."
    )
    parser.add_argument(
        "--model", required=True, help="Path to <out>_model.pth produced by the trainer"
    )
    parser.add_argument(
        "--data",
        nargs="+",
        required=True,
        help="One or more test CSVs (already masked or clean)",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output prefix for predictions (e.g., runs/TT/test_reload)",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--batch_size", type=int, default=25)
    parser.add_argument(
        "--compare_ref",
        action="store_true",
        help="Compare against <model_prefix>_test.csv or a path passed via --ref_csv",
    )
    parser.add_argument(
        "--ref_csv",
        default=None,
        help="Optional explicit path to a reference predictions CSV",
    )
    args = parser.parse_args()

    # device
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if args.device == "cuda" and not torch.cuda.is_available():
            print(
                "[WARN] CUDA requested but unavailable; falling back to CPU",
                file=sys.stderr,
            )
            device = torch.device("cpu")

    # load bundle
    bundle = torch.load(args.model, map_location=device)
    model_class = bundle["model_class"]
    model_params = bundle["model_params"]
    scaler = bundle["scaler"]
    cpgs = list(map(str, bundle["cpgs"]))
    na_mask_value = float(bundle["na_mask"])

    # reconstruct
    model, nocategory = build_model_from_bundle(bundle, device)
    print(
        f"[INFO] Loaded model: {model_class} | nocategory inferred: {nocategory} | "
        f"#cat={int(model_params['categories'])} #con={int(model_params['num_continuous'])}"
    )
    print(f"[INFO] CpGs: {len(cpgs)} | NA mask value used in training: {na_mask_value}")

    # read and merge test datasets
    test_mth = []
    test_age = []
    for f in args.data:
        m, a = read_csv(f)
        test_mth.append(m)
        test_age.append(a)
    test_mth = pd.concat(test_mth, axis=0)
    test_age = np.concatenate(test_age)

    # reorder to training CpGs
    test_mth = rearrange_cols(test_mth, cpgs)

    # encode
    x_con, x_cat, y = encode_with_scaler(
        test_mth, test_age, scaler, na_mask_value, nocategory
    )
    smp = test_mth.index.astype(str).to_list()
    loader = DataLoader(
        CustomDataset(x_cat, x_con, y, smp), batch_size=args.batch_size, shuffle=False
    )

    # predict
    pred, true, smp_ids = predict(model, loader, device)
    out_csv = f"{args.out}_test_reload.csv"
    save_csv(smp_ids, true, pred, out_csv)
    mae, rmse, corr = compute_metrics(pred, true)
    print(f"[INFO] Saved predictions: {out_csv}")
    print(f"[INFO] Metrics: MAE={mae:.4f} RMSE={rmse:.4f} CORR={corr:.4f}")

    # optional compare to reference CSV
    if args.compare_ref:
        ref_csv = args.ref_csv
        if ref_csv is None:
            base = (
                args.model[:-10]
                if args.model.endswith("_model.pth")
                else os.path.splitext(args.model)[0]
            )
            ref_csv = f"{base}_test.csv"
        if os.path.exists(ref_csv):
            ref = pd.read_csv(ref_csv)
            cur = pd.read_csv(out_csv)
            m = cur.merge(
                ref[["SampleID", "PredAge"]].rename(columns={"PredAge": "RefPredAge"}),
                on="SampleID",
                how="inner",
            )
            if len(m) == 0:
                print(
                    f"[WARN] No overlapping SampleID between predictions and {ref_csv}"
                )
            else:
                diffs = np.abs(
                    m["PredAge"].to_numpy(dtype=float)
                    - m["RefPredAge"].to_numpy(dtype=float)
                )
                print(
                    f"[INFO] Comparison vs reference ({ref_csv}): "
                    f"N={len(m)}  max|Δ|={diffs.max():.8f}  mean|Δ|={diffs.mean():.8f}  median|Δ|={np.median(diffs):.8f}"
                )
        else:
            print(f"[WARN] Reference CSV not found: {ref_csv}")


if __name__ == "__main__":
    main()
