import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from featurizer import featurize_mol

IN_PATH = os.path.join("outputs", "day1_processed_molecules.csv")
df = pd.read_csv(IN_PATH)

X_list, fp_bvs, scaffolds, valid_idx = [], [], [], []
for idx, smi in enumerate(df["SMILES"]):
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        continue
    feat, bv = featurize_mol(mol)
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    X_list.append(feat)
    fp_bvs.append(bv)
    scaffolds.append(scaf)
    valid_idx.append(idx)

df = df.iloc[valid_idx].reset_index(drop=True)
X = np.vstack(X_list)
y = df["Exp_LogD"].values
df["Scaffold"] = scaffolds

print(f"混合特征矩阵维度: {X.shape} (2048 Morgan + 8 理化/电离描述符)")

# Random Split
idx_all = np.arange(len(df))
train_idx_rand, test_idx_rand = train_test_split(idx_all, test_size=0.2, random_state=42)

# Scaffold Split
scaf_to_indices = defaultdict(list)
for i, s in enumerate(df["Scaffold"]):
    scaf_to_indices[s].append(i)
scaf_sets = sorted(scaf_to_indices.values(), key=lambda x: len(x), reverse=True)
train_cutoff = int(0.8 * len(df))
train_idx_scaf, test_idx_scaf = [], []
for s_indices in scaf_sets:
    if len(train_idx_scaf) + len(s_indices) <= train_cutoff:
        train_idx_scaf.extend(s_indices)
    else:
        test_idx_scaf.extend(s_indices)
train_idx_scaf = np.array(train_idx_scaf)
test_idx_scaf = np.array(test_idx_scaf)

def eval_v2(name, tr_idx, te_idx):
    rf = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
    rf.fit(X[tr_idx], y[tr_idx])
    y_true = y[te_idx]
    # 计算 150 棵树的均值与标准差（不确定性）
    tree_preds = np.array([tree.predict(X[te_idx]) for tree in rf.estimators_])
    y_pred = tree_preds.mean(axis=0)
    y_std = tree_preds.std(axis=0)

    return {
        "Split": name,
        "V2_MAE": mean_absolute_error(y_true, y_pred),
        "V2_RMSE": root_mean_squared_error(y_true, y_pred),
        "V2_R2": r2_score(y_true, y_pred),
        "Mean_Uncertainty(Std)": y_std.mean(),
    }, y_true, y_pred, y_std

print("正在训练 V2 混合特征模型 (Random Split)...")
m_rand, yt_r, yp_r, ys_r = eval_v2("Random Split", train_idx_rand, test_idx_rand)
print("正在训练 V2 混合特征模型 (Scaffold Split)...")
m_scaf, yt_s, yp_s, ys_s = eval_v2("Scaffold Split", train_idx_scaf, test_idx_scaf)

res_table = pd.DataFrame([m_rand, m_scaf]).round(3)
print("\n--- V2 混合特征模型评估结果 ---")
print(res_table.to_string(index=False))

# 可视化：Scaffold Split 下预测误差 vs 模型不确定性(Std)
abs_err_s = np.abs(yt_s - yp_s)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
lims = [-1.5, 5.5]

sc = axes[0].scatter(yt_s, yp_s, c=ys_s, cmap="viridis", alpha=0.65, s=22)
plt.colorbar(sc, ax=axes[0], label="Model Uncertainty (Tree Std)")
axes[0].plot(lims, lims, "r--", alpha=0.8)
axes[0].set_xlim(lims)
axes[0].set_ylim(lims)
axes[0].set_title(f"V2 Scaffold Split (R2={m_scaf['V2_R2']:.3f}, RMSE={m_scaf['V2_RMSE']:.3f})")
axes[0].set_xlabel("Experimental LogD")
axes[0].set_ylabel("V2 Predicted LogD")
axes[0].grid(True, linestyle="--", alpha=0.4)

sns.scatterplot(x=ys_s, y=abs_err_s, alpha=0.5, s=20, color="#DD8452", ax=axes[1])
axes[1].set_title("Uncertainty (Std) vs Actual Prediction Error")
axes[1].set_xlabel("Model Uncertainty (150-Tree Std)")
axes[1].set_ylabel("Absolute Error |True - Pred|")
axes[1].grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
out_img = os.path.join("outputs", "day3_v2_hybrid_uncertainty.png")
plt.savefig(out_img, dpi=150)
print(f"\nV2 评估与不确定性图已保存至: {out_img}")

# 用全量 4,200 个分子训练 V2 最终模型，并连同训练集指纹一起打包保存（用于适用域 AD 检查）
os.makedirs("models", exist_ok=True)
final_rf = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
final_rf.fit(X, y)
bundle = {
    "model": final_rf,
    "train_fps": fp_bvs,
}
bundle_path = os.path.join("models", "logd_rf_v2_bundle.pkl")
joblib.dump(bundle, bundle_path)
print(f"V2 完整模型包（含适用域指纹库）已保存至: {bundle_path}")
