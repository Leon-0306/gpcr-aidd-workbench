import json
import os
import sys
import joblib
import numpy as np
from rdkit import Chem

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from featurizer import featurize_mol, featurize_mol_v3

BUNDLE_V3_PATH = os.path.join(BASE_DIR, "models", "logd_v3_bundle.pkl")
BUNDLE_V2_PATH = os.path.join(BASE_DIR, "models", "logd_rf_v2_bundle.pkl")


def main():
    smiles_list = [line.strip() for line in sys.stdin if line.strip()]
    if not smiles_list:
        print(json.dumps({"version": 1, "payload": {"predictions": []}}))
        return

    use_v3 = os.path.exists(BUNDLE_V3_PATH)
    bundle = joblib.load(BUNDLE_V3_PATH if use_v3 else BUNDLE_V2_PATH)

    valid_indices = []
    valid_feats = []
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            feat, _ = featurize_mol_v3(mol) if use_v3 else featurize_mol(mol)
            valid_indices.append(idx)
            valid_feats.append(feat)

    # 无效 SMILES 返回 None，REINVENT4 会自动将其视为 0 分
    preds = [None] * len(smiles_list)
    if valid_feats:
        X_batch = np.vstack(valid_feats)
        if use_v3:
            w = bundle["weights"]
            batch_preds = (
                w["lgb"] * bundle["lgb"].predict(X_batch)
                + w["xgb"] * bundle["xgb"].predict(X_batch)
                + w["rf"] * bundle["rf"].predict(X_batch)
            )
        else:
            batch_preds = bundle["model"].predict(X_batch)
        for pos, val in zip(valid_indices, batch_preds):
            preds[pos] = round(float(val), 4)

    # 严格按 REINVENT4 ExternalProcess 协议输出纯 JSON 到 stdout
    print(json.dumps({"version": 1, "payload": {"predictions": preds}}))


if __name__ == "__main__":
    main()
