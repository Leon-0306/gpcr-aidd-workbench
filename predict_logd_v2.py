import os
import sys
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, FilterCatalog, QED, RDConfig

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer

from featurizer import featurize_mol

BUNDLE_PATH = os.path.join("models", "logd_rf_v2_bundle.pkl")


def load_pains_catalog():
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    return FilterCatalog.FilterCatalog(params)


def get_confidence_label(max_sim, pred_std):
    if max_sim >= 0.45 and pred_std <= 0.65:
        return "High (In-Domain)"
    if max_sim >= 0.30 and pred_std <= 0.90:
        return "Medium"
    return "Low (Out-of-Domain)"


def range_score(val, low_ideal, high_ideal, low_min, high_max):
    """宽容区间打分函数：理想区间得 1.0，超出边界线性衰减至 0.0"""
    if low_ideal <= val <= high_ideal:
        return 1.0
    if val < low_ideal:
        return max(0.0, (val - low_min) / (low_ideal - low_min)) if low_ideal > low_min else 0.0
    return max(0.0, (high_max - val) / (high_max - high_ideal)) if high_max > high_ideal else 0.0


def compute_mpo_score(pred_logd, sa_score, qed_val, tpsa, is_pains):
    """多目标综合打分 (0.00 ~ 1.00)：LogD(40%) + SA(25%) + QED(20%) + TPSA(15%)，PAINS 罚分"""
    s_logd = range_score(pred_logd, 1.0, 3.0, -0.5, 4.5)
    s_sa = 1.0 if sa_score <= 3.5 else max(0.0, (6.5 - sa_score) / 3.0)
    s_tpsa = range_score(tpsa, 20.0, 120.0, 0.0, 160.0)

    mpo = 0.40 * s_logd + 0.25 * s_sa + 0.20 * qed_val + 0.15 * s_tpsa
    if is_pains:
        mpo *= 0.20
    return round(float(mpo), 3)


def predict_v2(smiles_list):
    if not os.path.exists(BUNDLE_PATH):
        raise FileNotFoundError(f"未找到 {BUNDLE_PATH}，请先运行 day3_v2_hybrid_uncertainty.py！")

    bundle = joblib.load(BUNDLE_PATH)
    rf = bundle["model"]
    train_fps = bundle["train_fps"]
    pains_catalog = load_pains_catalog()

    valid_items = []
    invalid_rows = []
    for name, smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            invalid_rows.append({"Name": name, "Confidence": "Invalid SMILES", "MPO_Score": -1.0})
        else:
            feat, bv = featurize_mol(mol)
            valid_items.append((name, smi, mol, feat, bv))

    rows = list(invalid_rows)
    if valid_items:
        # 批量矩阵推理，大幅提升打分速度
        X_batch = np.vstack([item[3] for item in valid_items])
        tree_preds = np.array([tree.predict(X_batch) for tree in rf.estimators_])
        pred_means = tree_preds.mean(axis=0)
        pred_stds = tree_preds.std(axis=0)

        for i, (name, smi, mol, _, bv) in enumerate(valid_items):
            pred_logd = float(pred_means[i])
            pred_std = float(pred_stds[i])
            max_sim = float(max(DataStructs.BulkTanimotoSimilarity(bv, train_fps)))

            clogp = Descriptors.MolLogP(mol)
            tpsa = Descriptors.TPSA(mol)
            sa = sascorer.calculateScore(mol)
            qed_val = QED.qed(mol)
            is_pains = pains_catalog.HasMatch(mol)

            mpo = compute_mpo_score(pred_logd, sa, qed_val, tpsa, is_pains)
            conf = get_confidence_label(max_sim, pred_std)

            rows.append({
                "Name": name,
                "MPO_Score": mpo,
                "Pred_LogD": round(pred_logd, 2),
                "cLogP": round(clogp, 2),
                "SA_Score": round(sa, 2),
                "QED": round(qed_val, 2),
                "TPSA": round(tpsa, 1),
                "Std": round(pred_std, 2),
                "Max_Sim": round(max_sim, 2),
                "Confidence": conf,
                "PAINS": "YES" if is_pains else "Clean",
            })

    res_df = pd.DataFrame(rows).sort_values("MPO_Score", ascending=False).reset_index(drop=True)
    return res_df

if __name__ == "__main__":
    if len(sys.argv) > 1:
        inputs = [(f"Custom_{i+1}", s) for i, s in enumerate(sys.argv[1:])]
    else:
        inputs = [
            ("Aspirin (Acid)", "CC(=O)Oc1ccccc1C(=O)O"),
            ("Ibuprofen (Acid)", "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O"),
            ("Propranolol (Amine Base)", "CC(C)NCC(O)COc1cccc2ccccc12"),
            ("Caffeine (Neutral)", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
        ]

    res = predict_v2(inputs)
    print("\n--- V2 多目标小分子打分器结果 (按 MPO_Score 降序排列) ---")
    print(res.to_string(index=False))
