import os
import sys
import joblib
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, FilterCatalog, rdFingerprintGenerator

MODEL_PATH = os.path.join("models", "logd_rf_model.pkl")

def load_pains_catalog():
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    return FilterCatalog.FilterCatalog(params)

def predict_molecules(smiles_list):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"未找到模型文件 {MODEL_PATH}，请先运行 day3_qsar_scaffold_split.py 生成模型！")

    rf = joblib.load(MODEL_PATH)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    pains_catalog = load_pains_catalog()

    rows = []
    for name, smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            rows.append({"Name": name, "SMILES": smi, "Status": "Invalid SMILES"})
            continue

        fp = mfg.GetFingerprintAsNumPy(mol).reshape(1, -1)
        pred_logd = float(rf.predict(fp)[0])
        clogp = Descriptors.MolLogP(mol)
        mw = Descriptors.MolWt(mol)
        tpsa = Descriptors.TPSA(mol)
        is_pains = pains_catalog.HasMatch(mol)

        rows.append({
            "Name": name,
            "MW": round(mw, 1),
            "TPSA": round(tpsa, 1),
            "cLogP(Neutral)": round(clogp, 2),
            "Pred_LogD(pH7.4)": round(pred_logd, 2),
            "PAINS_Alert": "YES" if is_pains else "Clean",
            "SMILES": smi,
        })

    return pd.DataFrame(rows)

if __name__ == "__main__":
    # 支持命令行传入自定义 SMILES：python predict_logd.py "CCO"
    if len(sys.argv) > 1:
        inputs = [(f"Custom_{i+1}", s) for i, s in enumerate(sys.argv[1:])]
    else:
        # 默认用 4 个经典上市药物做演示（覆盖酸性、碱性、中性分子）
        inputs = [
            ("Aspirin (Acid)", "CC(=O)Oc1ccccc1C(=O)O"),
            ("Ibuprofen (Acid)", "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O"),
            ("Propranolol (Amine Base)", "CC(C)NCC(O)COc1cccc2ccccc12"),
            ("Caffeine (Neutral)", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
        ]

    res = predict_molecules(inputs)
    print("\n--- 自定义小分子 LogD & 成药性快速评估结果 ---")
    print(res.to_string(index=False))
