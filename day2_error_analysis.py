import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from rdkit import Chem

IN_PATH = os.path.join("outputs", "day1_processed_molecules.csv")
df = pd.read_csv(IN_PATH)

# 计算预测偏差
df["Diff"] = df["cLogP"] - df["Exp_LogD"]
df["Abs_Diff"] = df["Diff"].abs()

# 定义生理 pH 7.4 下常见可电离基团的 SMARTS
smarts_patterns = {
    "Carboxylic_Acid": Chem.MolFromSmarts("[CX3](=O)[OX2H1,O-]"),
    "Aliphatic_Amine": Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(N[a]);!$(NS(=O)=O);!$([N+])]"),
    "Sulfonamide": Chem.MolFromSmarts("[SX4](=[OX1])(=[OX1])[NX3]"),
    "Tetrazole": Chem.MolFromSmarts("c1nnnn1"),
}

def classify_ionization(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return "Invalid"
    has_acid = mol.HasSubstructMatch(smarts_patterns["Carboxylic_Acid"]) or mol.HasSubstructMatch(smarts_patterns["Tetrazole"])
    has_amine = mol.HasSubstructMatch(smarts_patterns["Aliphatic_Amine"])
    has_sulfonamide = mol.HasSubstructMatch(smarts_patterns["Sulfonamide"])

    if has_acid and has_amine:
        return "Zwitterion (Acid+Amine)"
    if has_acid:
        return "Acid (-COOH/Tetrazole)"
    if has_amine:
        return "Base (Aliphatic Amine)"
    if has_sulfonamide:
        return "Weak Acid (Sulfonamide)"
    return "Neutral / Other"

df["Ionization_Group"] = df["SMILES"].apply(classify_ionization)

# 统计各组的误差表现
summary = (
    df.groupby("Ionization_Group")
    .agg(
        Count=("Exp_LogD", "count"),
        Mean_cLogP=("cLogP", "mean"),
        Mean_Exp_LogD=("Exp_LogD", "mean"),
        Mean_Bias=("Diff", "mean"),
        MAE=("Abs_Diff", "mean"),
    )
    .round(2)
    .sort_values("MAE", ascending=False)
)

print("--- 各官能团类别的 cLogP vs 实验 LogD 偏差统计 ---")
print(summary.to_string())

# 导出偏差最大的 Top 20 分子供进一步结构检查
top_err = df.sort_values("Abs_Diff", ascending=False).head(20)
top_err_path = os.path.join("outputs", "day2_top_discrepancies.csv")
top_err.to_csv(top_err_path, index=False)
print(f"\n偏差最大的 Top 20 分子已保存至: {top_err_path}")
print("Top 5 偏差最大分子示例:")
print(top_err[["CMPD_CHEMBLID", "Ionization_Group", "cLogP", "Exp_LogD", "Diff"]].head(5).to_string(index=False))

# 可视化：左图散点对比，右图各组偏差箱线图
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

order = [
    "Neutral / Other",
    "Weak Acid (Sulfonamide)",
    "Base (Aliphatic Amine)",
    "Acid (-COOH/Tetrazole)",
    "Zwitterion (Acid+Amine)",
]
palette = {
    "Neutral / Other": "#4C72B0",
    "Weak Acid (Sulfonamide)": "#8172B3",
    "Base (Aliphatic Amine)": "#55A868",
    "Acid (-COOH/Tetrazole)": "#DD8452",
    "Zwitterion (Acid+Amine)": "#C44E52",
}

sns.scatterplot(
    data=df,
    x="cLogP",
    y="Exp_LogD",
    hue="Ionization_Group",
    hue_order=order,
    palette=palette,
    alpha=0.55,
    s=20,
    ax=axes[0],
)
lims = [-3, 8]
axes[0].plot(lims, lims, "k--", alpha=0.7, label="y = x (Ideal)")
axes[0].set_xlim(lims)
axes[0].set_ylim([-2.5, 6])
axes[0].set_title("cLogP vs Experimental LogD by Ionization Group")
axes[0].set_xlabel("Calculated cLogP (Neutral Assumption)")
axes[0].set_ylabel("Experimental LogD (pH 7.4)")
axes[0].legend(fontsize=8, loc="upper left")
axes[0].grid(True, linestyle="--", alpha=0.4)

sns.boxplot(
    data=df,
    x="Ionization_Group",
    y="Diff",
    hue="Ionization_Group",
    order=order,
    palette=palette,
    legend=False,
    ax=axes[1],
)
axes[1].axhline(0, color="black", linestyle="--", alpha=0.7)
axes[1].set_title("Prediction Bias (cLogP - Exp_LogD) Distribution")
axes[1].set_xlabel("")
axes[1].set_ylabel("Bias = cLogP - Exp_LogD")
axes[1].tick_params(axis="x", rotation=20)
axes[1].grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
out_img = os.path.join("outputs", "day2_ionization_bias.png")
plt.savefig(out_img, dpi=150)
print(f"可视化分析图已保存至: {out_img}")
