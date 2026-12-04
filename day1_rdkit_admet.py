import os
import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import Descriptors, FilterCatalog

os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

DATA_PATH = os.path.join("data", "lipophilicity_az.csv")
URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv"

# 1. 下载或读取公开的阿斯利康脂溶性 (LogD) 数据集
if not os.path.exists(DATA_PATH):
    print("正在从公开数据源下载 AstraZeneca Lipophilicity 数据集...")
    resp = requests.get(URL, timeout=60)
    resp.raise_for_status()
    with open(DATA_PATH, "wb") as f:
        f.write(resp.content)
    print(f"已保存至 {DATA_PATH}")
else:
    print(f"从本地缓存读取: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
print(f"数据集加载完成，共 {len(df)} 个分子！前 5 行：")
print(df.head())

# 2. 初始化 RDKit PAINS 过滤器（排查高通量筛选假阳性结构）
params = FilterCatalog.FilterCatalogParams()
params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
pains_catalog = FilterCatalog.FilterCatalog(params)

# 3. 批量计算理化性质 & 检查 PAINS
results = []
for _, row in df.iterrows():
    mol = Chem.MolFromSmiles(str(row["smiles"]))
    if mol is None:
        continue

    is_pains = pains_catalog.HasMatch(mol)
    pains_desc = pains_catalog.GetFirstMatch(mol).GetDescription() if is_pains else "Clean"

    mw = Descriptors.MolWt(mol)
    clogp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    hbd = Descriptors.NumHDonors(mol)
    hba = Descriptors.NumHAcceptors(mol)
    rot_bonds = Descriptors.NumRotatableBonds(mol)

    # Lipinski 五规则统计（允许违反 <= 1 条）
    violations = int(mw > 500) + int(clogp > 5) + int(hbd > 5) + int(hba > 10)

    results.append({
        "CMPD_CHEMBLID": row["CMPD_CHEMBLID"],
        "SMILES": row["smiles"],
        "Exp_LogD": row["exp"],
        "MW": round(mw, 2),
        "cLogP": round(clogp, 2),
        "TPSA": round(tpsa, 2),
        "HBD": hbd,
        "HBA": hba,
        "RotBonds": rot_bonds,
        "Lipinski_Violations": violations,
        "Is_PAINS": is_pains,
        "PAINS_Alert": pains_desc,
    })

res_df = pd.DataFrame(results)
res_df.to_csv(os.path.join("outputs", "day1_processed_molecules.csv"), index=False)

# 4. 输出质控与性质统计
print("\n--- 数据集质控与性质概览 ---")
print(f"有效解析分子数: {len(res_df)} / {len(df)}")
print(f"符合 Lipinski 五规则 (违反<=1项) 比例: {(res_df['Lipinski_Violations'] <= 1).mean():.1%}")
print(f"命中 PAINS 假阳性预警结构的分子数: {res_df['Is_PAINS'].sum()} / {len(res_df)}")
if res_df["Is_PAINS"].sum() > 0:
    print("常见命中的 PAINS 类型 Top 5:")
    print(res_df[res_df["Is_PAINS"]]["PAINS_Alert"].value_counts().head(5))

# 5. 可视化：对比 RDKit 计算的 cLogP 与真实实验测得的 LogD
plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=res_df,
    x="cLogP",
    y="Exp_LogD",
    hue="Is_PAINS",
    palette={False: "#4C72B0", True: "#DD4444"},
    alpha=0.6,
    s=25,
)
plt.title("RDKit Calculated cLogP vs Experimental LogD (AstraZeneca)")
plt.xlabel("RDKit Calculated cLogP")
plt.ylabel("Experimental LogD (pH 7.4)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
out_img = os.path.join("outputs", "day1_logp_vs_logd.png")
plt.savefig(out_img, dpi=150)
print(f"\n分析结果表已保存至: outputs/day1_processed_molecules.csv")
print(f"可视化图表已保存至: {out_img}")
