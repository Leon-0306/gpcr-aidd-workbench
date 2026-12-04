import os
import time
from collections import defaultdict

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from featurizer import featurize_mol_v3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IN_PATH = os.path.join(BASE_DIR, "outputs", "day1_processed_molecules.csv")
OUT_BUNDLE = os.path.join(BASE_DIR, "models", "logd_v3_bundle.pkl")


def build_models():
    lgbm = lgb.LGBMRegressor(
        n_estimators=800,
        learning_rate=0.04,
        num_leaves=31,
        subsample_for_bin=5000,
        colsample_bytree=0.5,
        subsample=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    xgbm = xgb.XGBRegressor(
        n_estimators=800,
        learning_rate=0.04,
        max_depth=6,
        colsample_bytree=0.5,
        subsample=0.8,
        reg_alpha=0.1,
        reg_lambda=1.5,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    rf = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
    return lgbm, xgbm, rf


def main():
    t0 = time.time()
    df = pd.read_csv(IN_PATH)
    X_list, fp_bvs, scaffolds, valid_idx = [], [], [], []

    print("Extracting V3 features (2048 Count Morgan + 167 MACCS + 27 pH 7.4/physchem)...")
    for idx, smi in enumerate(df["SMILES"]):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        f3, bv = featurize_mol_v3(mol)
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        X_list.append(f3)
        fp_bvs.append(bv)
        scaffolds.append(scaf)
        valid_idx.append(idx)

    df = df.iloc[valid_idx].reset_index(drop=True)
    X = np.vstack(X_list)
    y = df["Exp_LogD"].values

    # 1. 80/20 Scaffold Split 验证指标
    scaf_to_indices = defaultdict(list)
    for i, s in enumerate(scaffolds):
        scaf_to_indices[s].append(i)
    scaf_sets = sorted(scaf_to_indices.values(), key=lambda x: len(x), reverse=True)
    train_cutoff = int(0.8 * len(df))
    tr_idx, te_idx = [], []
    for s_indices in scaf_sets:
        if len(tr_idx) + len(s_indices) <= train_cutoff:
            tr_idx.extend(s_indices)
        else:
            te_idx.extend(s_indices)
    tr_idx = np.array(tr_idx)
    te_idx = np.array(te_idx)

    lgb_val, xgb_val, rf_val = build_models()
    lgb_val.fit(X[tr_idx], y[tr_idx])
    xgb_val.fit(X[tr_idx], y[tr_idx])
    rf_val.fit(X[tr_idx], y[tr_idx])

    p_val = 0.45 * lgb_val.predict(X[te_idx]) + 0.45 * xgb_val.predict(X[te_idx]) + 0.10 * rf_val.predict(X[te_idx])
    metrics = {
        "mae": round(float(mean_absolute_error(y[te_idx], p_val)), 4),
        "rmse": round(float(root_mean_squared_error(y[te_idx], p_val)), 4),
        "r2": round(float(r2_score(y[te_idx], p_val)), 4),
    }
    print(f"80/20 Scaffold Split V3 Ensemble: MAE={metrics['mae']}, RMSE={metrics['rmse']}, R2={metrics['r2']}")

    # 2. 全量 4,200 化合物训练生产模型并打包
    print("Training production V3 Ensemble on all 4,200 compounds...")
    lgb_full, xgb_full, rf_full = build_models()
    lgb_full.fit(X, y)
    xgb_full.fit(X, y)
    rf_full.fit(X, y)

    os.makedirs(os.path.dirname(OUT_BUNDLE), exist_ok=True)
    joblib.dump(
        {
            "version": "v3_ensemble",
            "weights": {"lgb": 0.45, "xgb": 0.45, "rf": 0.10},
            "lgb": lgb_full,
            "xgb": xgb_full,
            "rf": rf_full,
            "train_fps": fp_bvs,
            "metrics": metrics,
        },
        OUT_BUNDLE,
        compress=3,
    )
    print(f"Saved production bundle: {OUT_BUNDLE} (total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
