import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# 1. 读取 Day 1 处理好的 4,200 个分子
IN_PATH = os.path.join("outputs", "day1_processed_molecules.csv")
df = pd.read_csv(IN_PATH)

# 2. 生成 ECFP4 (Morgan) 分子指纹 & 提取 Murcko 核心骨架
mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

fps = []
scaffolds = []
valid_idx = []

for idx, smi in enumerate(df["SMILES"]):
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        continue
    fp = mfg.GetFingerprintAsNumPy(mol)
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    fps.append(fp)
    scaffolds.append(scaf)
    valid_idx.append(idx)

df = df.iloc[valid_idx].reset_index(drop=True)
X = np.array(fps)
y = df["Exp_LogD"].values
df["Scaffold"] = scaffolds

print(f"有效分子数: {len(df)}, 唯一 Murcko 核心骨架数: {df['Scaffold'].nunique()}")

# 3. 划分方式 A：随机划分 (Random Split, 80/20)
idx_all = np.arange(len(df))
train_idx_rand, test_idx_rand = train_test_split(idx_all, test_size=0.2, random_state=42)

# 4. 划分方式 B：按骨架划分 (Scaffold Split, 80/20)
# 确保测试集里的骨架在训练集中从未出现过，模拟真实新药研发的“跨骨架泛化”
scaf_to_indices = defaultdict(list)
for i, s in enumerate(df["Scaffold"]):
    scaf_to_indices[s].append(i)

# 按骨架包含的分子数从大到小排序（工业界常见做法：常见骨架放训练集，其余放测试集）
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

print(f"Random Split -> 训练集: {len(train_idx_rand)}, 测试集: {len(test_idx_rand)}")
print(f"Scaffold Split -> 训练集: {len(train_idx_scaf)}, 测试集: {len(test_idx_scaf)}")

# 5. 训练随机森林模型并评估
def evaluate_split(name, train_idx, test_idx):
    rf = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
    rf.fit(X[train_idx], y[train_idx])
    y_pred = rf.predict(X[test_idx])
    y_true = y[test_idx]
    clogp_base = df.iloc[test_idx]["cLogP"].values

    metrics = {
        "Split": name,
        "RF_MAE": mean_absolute_error(y_true, y_pred),
        "RF_RMSE": root_mean_squared_error(y_true, y_pred),
        "RF_R2": r2_score(y_true, y_pred),
        "cLogP_MAE": mean_absolute_error(y_true, clogp_base),
        "cLogP_RMSE": root_mean_squared_error(y_true, clogp_base),
        "cLogP_R2": r2_score(y_true, clogp_base),
    }
    return metrics, y_true, y_pred

print("\n正在训练 Random Split 模型...")
m_rand, y_true_rand, y_pred_rand = evaluate_split("Random Split", train_idx_rand, test_idx_rand)

print("正在训练 Scaffold Split 模型...")
m_scaf, y_true_scaf, y_pred_scaf = evaluate_split("Scaffold Split", train_idx_scaf, test_idx_scaf)

res_table = pd.DataFrame([m_rand, m_scaf]).round(3)
print("\n--- 模型评估对比 (Random Forest vs 传统 cLogP) ---")
print(res_table.to_string(index=False))

# 6. 可视化对比：Random Split vs Scaffold Split 预测散点图
fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
lims = [-1.5, 5.5]

for ax, title, yt, yp, m in [
    (axes[0], f"Random Split (Test R2={m_rand['RF_R2']:.3f}, RMSE={m_rand['RF_RMSE']:.3f})", y_true_rand, y_pred_rand, m_rand),
    (axes[1], f"Scaffold Split (Test R2={m_scaf['RF_R2']:.3f}, RMSE={m_scaf['RF_RMSE']:.3f})", y_true_scaf, y_pred_scaf, m_scaf),
]:
    sns.scatterplot(x=yt, y=yp, alpha=0.5, s=22, color="#4C72B0", ax=ax)
    ax.plot(lims, lims, "r--", alpha=0.8, label="Ideal (y = x)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title(title)
    ax.set_xlabel("Experimental LogD (pH 7.4)")
    ax.set_ylabel("Random Forest Predicted LogD")
    ax.legend(loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
out_img = os.path.join("outputs", "day3_random_vs_scaffold_split.png")
plt.savefig(out_img, dpi=150)
print(f"\n对比图已保存至: {out_img}")

# 7. 使用全部 4,200 个分子训练最终生产模型并持久化保存为 .pkl
os.makedirs("models", exist_ok=True)
final_rf = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
final_rf.fit(X, y)
model_path = os.path.join("models", "logd_rf_model.pkl")
joblib.dump(final_rf, model_path)
print(f"最终 LogD 预测模型已保存至: {model_path}")
