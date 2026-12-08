import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Draw, FilterCatalog, QED, RDConfig

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer
from dock_vina_batch import dock_with_stereoisomers
from featurizer import featurize_mol, featurize_mol_v3

BUNDLE_V3_PATH = os.path.join(BASE_DIR, "models", "logd_v3_bundle.pkl")
BUNDLE_PATH = os.path.join(BASE_DIR, "models", "logd_rf_v2_bundle.pkl")
CHEMPROP_PYTHON = os.path.join(BASE_DIR, ".venv_reinvent", "Scripts", "python.exe")
CHEMPROP_CLI = os.path.join(BASE_DIR, "chemprop_predict_cli.py")
CHEMPROP_CKPT = os.path.join(BASE_DIR, "models", "logd_chemprop_prod.ckpt")
REINVENT_EXE = os.path.join(BASE_DIR, ".venv_reinvent", "Scripts", "reinvent.exe")
SCORER_PY = os.path.join(BASE_DIR, "reinvent_logd_scorer.py").replace("\\", "/")
MOL2MOL_PRIOR = os.path.join(
    BASE_DIR, "REINVENT4", "priors", "pubchem_ecfp4_with_count_with_rank_reinvent4_dict_voc.prior"
)
DENOVO_PRIOR = os.path.join(BASE_DIR, "REINVENT4", "priors", "reinvent_pubchem.prior")
VINA_EXE = os.path.join(BASE_DIR, "tools", "vina_1.2.7_win.exe")
MEEKO_RECEPTOR_EXE = os.path.join(BASE_DIR, ".venv", "Scripts", "mk_prepare_receptor.exe")
WEB_RUNS_DIR = os.path.join(BASE_DIR, "outputs", "web_runs")

# 精选 Brenk 核心高反应性 SMARTS，用于 REINVENT4 Mode B 实时 CustomAlerts 拦截
BRENK_CORE_SMARTS = [
    "[#8][#8]",                      # Peroxide
    "c1ccc(O)c(O)c1",                # Catechol
    "[CX3](=[OX1])[F,Cl,Br,I]",      # Acyl halide
    "[CX4][Cl,Br,I]",                # Alkyl halide
    "[CX3H1](=O)[#6]",               # Aldehyde
    "C1OC1",                         # Epoxide
    "[NX2]=[NX2]",                   # Diazo / azo
    "[NX1]#[NX2]",                   # Azide / diazonium
    "[#6]=[#6]-[CX3]=O",             # Michael acceptor (enone/enal)
    "[SX4](=O)(=O)[F,Cl,Br,I]",      # Sulfonyl halide
    "[CX3](=O)O[CX3](=O)",           # Anhydride
    "[NX3][NX3]",                    # Hydrazine
    "[SX2H1]",                       # Free thiol
    "[NX2]=O",                       # Nitroso
]

st.set_page_config(page_title="LogD-Guard | 小分子 LogD & 成药性打分台", page_icon="🧪", layout="wide")


@st.cache_resource
def load_resources():
    use_v3 = os.path.exists(BUNDLE_V3_PATH)
    bundle = joblib.load(BUNDLE_V3_PATH if use_v3 else BUNDLE_PATH)
    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(pains_params)

    brenk_params = FilterCatalog.FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(brenk_params)
    return bundle, use_v3, pains_cat, brenk_cat


def range_score(val, low_ideal, high_ideal, low_min, high_max):
    if low_ideal <= val <= high_ideal:
        return 1.0
    if val < low_ideal:
        return max(0.0, (val - low_min) / (low_ideal - low_min)) if low_ideal > low_min else 0.0
    return max(0.0, (high_max - val) / (high_max - high_ideal)) if high_max > high_ideal else 0.0


def get_confidence_label(max_sim, pred_std):
    if max_sim >= 0.45 and pred_std <= 0.65:
        return "High (In-Domain)"
    if max_sim >= 0.30 and pred_std <= 0.90:
        return "Medium"
    return "Low (Out-of-Domain)"


def predict_chemprop_logd(smiles_list):
    if not (smiles_list and os.path.exists(CHEMPROP_PYTHON) and os.path.exists(CHEMPROP_CLI) and os.path.exists(CHEMPROP_CKPT)):
        return None
    try:
        proc = subprocess.run(
            [CHEMPROP_PYTHON, CHEMPROP_CLI, "--ckpt", CHEMPROP_CKPT],
            input=json.dumps({"smiles": smiles_list}),
            text=True,
            capture_output=True,
            timeout=120,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        last_line = proc.stdout.strip().splitlines()[-1]
        data = json.loads(last_line)
        preds = data.get("preds")
        if isinstance(preds, list) and len(preds) == len(smiles_list):
            return np.array(preds, dtype=float)
    except Exception:
        return None
    return None


def pdbqt_model1_to_pdb(pdbqt_path: str) -> str:
    """Extract MODEL 1 from a Vina .pdbqt file and convert to a clean PDB block."""
    if not pdbqt_path or not os.path.exists(pdbqt_path):
        return ""
    ad_elem_map = {
        "A": "C", "C": "C", "NA": "N", "N": "N", "NS": "N",
        "OA": "O", "O": "O", "OS": "O", "SA": "S", "S": "S",
        "HD": "H", "H": "H", "F": "F", "CL": "CL", "BR": "BR",
        "I": "I", "P": "P", "MG": "MG", "ZN": "ZN", "FE": "FE",
    }
    lines_out = []
    in_model1 = False
    has_model_tag = False
    with open(pdbqt_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if line.startswith("MODEL"):
                has_model_tag = True
                if line.strip() == "MODEL 1" or line.strip().endswith(" 1"):
                    in_model1 = True
                else:
                    if in_model1:
                        break
                continue
            if line.startswith("ENDMDL"):
                if in_model1:
                    break
                continue
            if has_model_tag and not in_model1:
                continue
            if line.startswith(("ATOM", "HETATM")):
                parts = line.split()
                ad_type = parts[-1].upper() if parts else "C"
                elem = ad_elem_map.get(ad_type, ad_type[:2]).rjust(2)
                base = line[:66].ljust(66)
                rec = f"HETATM{base[6:17]}LIG L   1{base[26:66]}          {elem}"
                lines_out.append(rec)
    lines_out.append("END")
    return "\n".join(lines_out)


def render_3d_complex_html(receptor_pdb: str, ligand_pdb: str, viewer_id: str) -> str:
    rec_js = json.dumps(receptor_pdb)
    lig_js = json.dumps(ligand_pdb)
    return f"""
    <div id="{viewer_id}" style="width: 100%; height: 450px; position: relative; border: 1px solid #cbd5e1; border-radius: 8px; background: #0f172a;"></div>
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <script>
      (function() {{
        const el = document.getElementById("{viewer_id}");
        if (!window.$3Dmol || !el) return;
        const viewer = $3Dmol.createViewer(el, {{ backgroundColor: "#0f172a" }});
        const recModel = viewer.addModel({rec_js}, "pdb");
        const ligModel = viewer.addModel({lig_js}, "pdb");
        viewer.setStyle({{model: 0}}, {{cartoon: {{color: "#94a3b8", opacity: 0.78}}}});
        viewer.setStyle({{model: 0, within: {{distance: 5.0, sel: {{model: 1}}}}}}, {{
          cartoon: {{color: "#94a3b8", opacity: 0.78}},
          stick: {{radius: 0.14, colorscheme: "Jmol"}}
        }});
        viewer.addResLabels({{model: 0, within: {{distance: 4.5, sel: {{model: 1}}}}}}, {{
          font: "sans-serif", fontSize: 11, fontColor: "#e2e8f0",
          backgroundColor: "rgba(15,23,42,0.55)", backgroundOpacity: 0.6, showBackground: true
        }});
        viewer.setStyle({{model: 1}}, {{stick: {{radius: 0.24, colorscheme: "cyanCarbon"}}}});
        viewer.zoomTo({{model: 1}});
        viewer.zoom(0.85);
        viewer.render();
      }})();
    </script>
    """


def score_molecules(items, logd_low, logd_high, use_hybrid=None):
    bundle, use_v3, pains_cat, brenk_cat = load_resources()
    if use_hybrid is None:
        use_hybrid = bool(st.session_state.get("use_hybrid", False))
    train_fps = bundle["train_fps"]
    rf = bundle["rf"] if use_v3 else bundle["model"]
    valid_items, invalid_rows = [], []

    for name, smi in items:
        mol = Chem.MolFromSmiles(str(smi).strip())
        if mol is None:
            invalid_rows.append({"Name": name, "SMILES": smi, "MPO_Score": -1.0, "Confidence": "Invalid SMILES"})
        else:
            feat, bv = featurize_mol_v3(mol) if use_v3 else featurize_mol(mol)
            valid_items.append((name, str(smi).strip(), mol, feat, bv))

    rows, mols_map = list(invalid_rows), {}
    if valid_items:
        X_batch = np.vstack([x[3] for x in valid_items])
        tree_preds = np.array([tree.predict(X_batch) for tree in rf.estimators_])
        pred_stds = tree_preds.std(axis=0)
        if use_v3:
            w = bundle["weights"]
            pred_means = (
                w["lgb"] * bundle["lgb"].predict(X_batch)
                + w["xgb"] * bundle["xgb"].predict(X_batch)
                + w["rf"] * tree_preds.mean(axis=0)
            )
            if use_hybrid:
                cp_preds = predict_chemprop_logd([x[1] for x in valid_items])
                if cp_preds is not None:
                    pred_means = 0.70 * cp_preds + 0.30 * pred_means
        else:
            pred_means = tree_preds.mean(axis=0)

        for i, (name, smi, mol, _, bv) in enumerate(valid_items):
            pred_logd = float(pred_means[i])
            pred_std = float(pred_stds[i])
            max_sim = float(max(DataStructs.BulkTanimotoSimilarity(bv, train_fps)))

            clogp = Descriptors.MolLogP(mol)
            tpsa = Descriptors.TPSA(mol)
            mw = Descriptors.MolWt(mol)
            sa = sascorer.calculateScore(mol)
            qed_val = QED.qed(mol)
            is_pains = pains_cat.HasMatch(mol)
            brenk_matches = [m.GetDescription() for m in brenk_cat.GetMatches(mol)]
            is_brenk = len(brenk_matches) > 0

            s_logd = range_score(pred_logd, logd_low, logd_high, logd_low - 1.5, logd_high + 1.5)
            s_sa = 1.0 if sa <= 3.5 else max(0.0, (6.5 - sa) / 3.0)
            s_tpsa = range_score(tpsa, 20.0, 120.0, 0.0, 160.0)
            mpo = 0.40 * s_logd + 0.25 * s_sa + 0.20 * qed_val + 0.15 * s_tpsa
            if is_pains or is_brenk:
                mpo *= 0.20

            rows.append({
                "Name": name,
                "MPO_Score": round(float(mpo), 3),
                "Pred_LogD": round(pred_logd, 2),
                "cLogP": round(clogp, 2),
                "SA_Score": round(sa, 2),
                "QED": round(qed_val, 2),
                "TPSA": round(tpsa, 1),
                "MW": round(mw, 1),
                "Std": round(pred_std, 2),
                "Max_Sim": round(max_sim, 2),
                "Confidence": get_confidence_label(max_sim, pred_std),
                "PAINS": "YES" if is_pains else "Clean",
                "Alerts": "; ".join(brenk_matches[:3]) if is_brenk else "Clean",
                "SMILES": smi,
            })
            mols_map[name] = mol

    df_out = pd.DataFrame(rows).sort_values("MPO_Score", ascending=False).reset_index(drop=True)
    return df_out, mols_map


# --- 页面主体 ---
chemprop_ready = os.path.exists(CHEMPROP_PYTHON) and os.path.exists(CHEMPROP_CKPT)
with st.sidebar:
    st.header("⚙️ 打分参数设置")
    logd_range = st.slider("理想 LogD (pH 7.4) 区间", min_value=-1.0, max_value=5.0, value=(1.0, 3.0), step=0.1)
    use_hybrid = st.checkbox(
        "启用 Hybrid 高精度复核 (Chemprop + V3, R²=0.719)",
        value=chemprop_ready,
        disabled=not chemprop_ready,
        key="use_hybrid",
        help="Mode A / 手动打分 / CSV 批量筛选启用图神经网络+树模型融合；Mode B RL 生成仍使用毫秒级 V3 Ensemble。",
    )
    if not chemprop_ready:
        st.caption("⏳ Chemprop 生产模型训练中/未就绪，当前自动使用 V3 Ensemble。")
    st.markdown("---")
    st.markdown(
        "**MPO 综合权重**\n"
        "- LogD 区间分：`40%`\n"
        "- SA 可合成性：`25%`\n"
        "- QED 类药性：`20%`\n"
        "- TPSA 透膜区间：`15%`\n"
        "- 命中 PAINS：总分乘 `0.2`"
    )

st.title("🧪 LogD-Guard：小分子 LogD (pH 7.4) & 成药性多目标打分台")
if use_hybrid:
    st.caption("基于 AstraZeneca 4,200 化合物构建 | Hybrid 融合模型 (0.70 Chemprop D-MPNN + 0.30 V3 集成) | Scaffold Split R² = 0.719, RMSE = 0.638")
else:
    st.caption("基于 AstraZeneca 4,200 化合物构建 | V3 集成模型 (LightGBM+XGBoost+RF · pH 7.4 电离+MACCS+Morgan) | Scaffold Split R² = 0.670, RMSE = 0.691")

def build_reinvent_toml(
    run_dir: str,
    mode: str,
    steps: int,
    batch_size: int,
    logd_low: float,
    logd_high: float,
    enable_reactive_alerts: bool,
    seed_smi_path: str = "",
) -> str:
    py_exe = sys.executable.replace("\\", "/")
    prefix = os.path.join(run_dir, "rl_out").replace("\\", "/")
    tb_dir = os.path.join(run_dir, "tb_logs").replace("\\", "/")
    resolved_json = os.path.join(run_dir, "resolved.json").replace("\\", "/")
    chkpt_file = os.path.join(run_dir, "agent.chkpt").replace("\\", "/")

    if mode == "Mol2Mol":
        prior = MOL2MOL_PRIOR.replace("\\", "/")
        mol2mol_block = (
            f"smiles_file = '{seed_smi_path.replace(chr(92), '/')}'\n"
            f'sample_strategy = "multinomial"\n'
            f"distance_threshold = 100\n"
        )
    else:
        prior = DENOVO_PRIOR.replace("\\", "/")
        mol2mol_block = ""

    alerts = [
        '"[#8][#8]"',
        '"c1ccc(O)c(O)c1"',
    ]
    if enable_reactive_alerts:
        alerts = [f'"{s}"' for s in BRENK_CORE_SMARTS]
    alerts_str = ",\n    ".join(alerts)

    return f"""run_type = "staged_learning"
device = "cpu"
tb_logdir = '{tb_dir}'
json_out_config = '{resolved_json}'

[parameters]
summary_csv_prefix = '{prefix}'
use_checkpoint = false
purge_memories = false
prior_file = '{prior}'
agent_file = '{prior}'
{mol2mol_block}batch_size = {batch_size}
randomize_smiles = true
tb_isim = false

[learning_strategy]
type = "dap"
sigma = 128
rate = 0.0001

[diversity_filter]
type = "IdenticalMurckoScaffold"
bucket_size = 25
minscore = 0.4

[[stage]]
chkpt_file = '{chkpt_file}'
termination = "simple"
max_score = 0.90
min_steps = 2
max_steps = {steps}

[stage.scoring]
type = "geometric_mean"

[[stage.scoring.component]]
[stage.scoring.component.ExternalProcess]
[[stage.scoring.component.ExternalProcess.endpoint]]
name = "LogD-Guard"
weight = 0.40

[stage.scoring.component.ExternalProcess.endpoint.params]
executable = '{py_exe}'
args = '{SCORER_PY}'
property = "predictions"

[stage.scoring.component.ExternalProcess.endpoint.transform]
type = "double_sigmoid"
low = {logd_low}
high = {logd_high}
coef_div = 1.0
coef_si = 10.0
coef_se = 10.0

[[stage.scoring.component]]
[stage.scoring.component.SAScore]
[[stage.scoring.component.SAScore.endpoint]]
name = "SA_Score"
weight = 0.25

[stage.scoring.component.SAScore.endpoint.transform]
type = "reverse_sigmoid"
low = 2.0
high = 5.0
k = 0.5

[[stage.scoring.component]]
[stage.scoring.component.Qed]
[[stage.scoring.component.Qed.endpoint]]
name = "QED"
weight = 0.20

[[stage.scoring.component]]
[stage.scoring.component.CustomAlerts]
[[stage.scoring.component.CustomAlerts.endpoint]]
name = "PAINS_Alerts"
weight = 0.15

[stage.scoring.component.CustomAlerts.endpoint.params]
smarts = [
    {alerts_str}
]
"""


def fetch_gpcr_afdb_and_pocket(gpcr_query: str):
    q = gpcr_query.strip().lower()
    if not q:
        return None, "请输入 GPCR 名称。"
    entry = q if "_" in q else f"{q}_human"
    try:
        req = urllib.request.Request(
            f"https://gpcrdb.org/services/protein/{entry}/",
            headers={"Accept": "application/json", "User-Agent": "LogD-Guard/1.0"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            prot = json.loads(resp.read().decode("utf-8"))
        acc = prot.get("accession", "")
        if not acc:
            return None, f"未在 GPCRdb 找到 `{entry}` 的 UniProt 编号。"

        req_res = urllib.request.Request(
            f"https://gpcrdb.org/services/residues/extended/{entry}/",
            headers={"Accept": "application/json", "User-Agent": "LogD-Guard/1.0"},
        )
        with urllib.request.urlopen(req_res, timeout=15) as resp:
            res_list = json.loads(resp.read().decode("utf-8"))

        target_bw = {"3.32", "5.42", "6.48", "6.55", "7.39"}
        pocket_resnums = set()
        for item in res_list:
            gn = str(item.get("display_generic_number") or "")
            bw = gn.split("x")[0] if "x" in gn else gn
            if bw in target_bw:
                pocket_resnums.add(int(item["sequence_number"]))

        pdb_url = ""
        try:
            req_af = urllib.request.Request(
                f"https://alphafold.ebi.ac.uk/api/prediction/{acc}",
                headers={"Accept": "application/json", "User-Agent": "LogD-Guard/1.0"},
            )
            with urllib.request.urlopen(req_af, timeout=15) as resp:
                af_list = json.loads(resp.read().decode("utf-8"))
            if af_list:
                pdb_url = af_list[0].get("pdbUrl", "")
        except Exception:
            pdb_url = ""

        return {
            "entry": entry,
            "accession": acc,
            "pdb_url": pdb_url,
            "pocket_resnums": sorted(pocket_resnums),
        }, None
    except Exception as ex:
        return None, f"获取 `{entry}` 口袋/AlphaFold 信息失败：{ex}"


def compute_pocket_center_from_resnums(pdb_path: str, chain_id: str, resnums):
    if not resnums:
        return None
    res_set = set(int(r) for r in resnums)
    coords = []
    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
                if chain_id and line[21] != chain_id:
                    continue
                try:
                    rnum = int(line[22:26].strip())
                except ValueError:
                    continue
                if rnum in res_set:
                    coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if not coords:
        return None
    return np.round(np.mean(coords, axis=0), 3).tolist()


def fetch_gpcrdb_structures(gpcr_query: str, target_state: str):
    q = gpcr_query.strip().lower()
    if not q:
        return [], "请输入 GPCR 名称（如 ADRB2、GLP1R、FFAR4 或 adrb2_human）。"
    entry = q if "_" in q else f"{q}_human"
    url = f"https://gpcrdb.org/services/structure/protein/{entry}/"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "LogD-Guard/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as ex:
        return [], f"GPCRdb 查询 `{entry}` 失败：{ex}"

    if not isinstance(data, list) or len(data) == 0:
        return [], f"`{entry}` 在 GPCRdb 中暂无已解析实验 PDB（可使用下方 AlphaFold DB 兜底 + 自动口袋定位）。"

    filtered = [s for s in data if str(s.get("state", "")).lower() == target_state.lower()]
    if not filtered:
        return [], f"`{entry}` 在 GPCRdb 中暂无标注为 `{target_state}` 的实验 PDB（可使用下方 AlphaFold DB 兜底 + 自动口袋定位）。"

    def _res_val(item):
        try:
            return float(str(item.get("resolution", "99")).split()[0])
        except Exception:
            return 99.0

    def _small_mol_lig(item):
        for lig in item.get("ligands", []) or []:
            if lig.get("type") == "Small molecule" and lig.get("PDB"):
                return lig
        return None

    # 优先排有小分子共晶配体、且分辨率更高的结构
    filtered.sort(key=lambda x: (0 if _small_mol_lig(x) else 1, _res_val(x)))
    results = []
    for item in filtered:
        lig = _small_mol_lig(item)
        res_str = str(item.get("resolution", "N/A"))
        chain = str(item.get("preferred_chain", "A") or "A")
        pdb_code = str(item.get("pdb_code", "")).upper()
        if lig:
            lig_code = str(lig.get("PDB", "")).upper()
            lig_desc = f"{lig_code} ({lig.get('name', '')[:24]}, {lig.get('function', '')})"
        else:
            lig_code = ""
            lig_desc = "无小分子配体（需手动填口袋坐标）"
        label = f"{pdb_code} | {target_state} | {res_str} | Chain {chain} | {lig_desc}"
        results.append({
            "label": label,
            "pdb_code": pdb_code,
            "chain": chain,
            "lig_code": lig_code,
            "state": target_state,
        })
    return results, None


def prepare_receptor_for_web(pdb_path: str, chain_id: str, out_dir: str, ligand_resname: str = "", manual_center=None, box_size=(20.0, 20.0, 20.0)):
    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    atom_lines = [l for l in lines if l.startswith("ATOM  ") and (not chain_id or l[21] == chain_id)]
    if not atom_lines:
        return None, None, f"未在 PDB 中找到链 `{chain_id}` 的蛋白 ATOM 记录。"

    clean_pdb = os.path.join(out_dir, "receptor_clean.pdb")
    with open(clean_pdb, "w", encoding="utf-8") as f:
        f.writelines(atom_lines)
        f.write("END\n")

    if manual_center is not None:
        cx, cy, cz = manual_center
    else:
        resname = ligand_resname.strip().upper()
        het_lines = [
            l for l in lines
            if l.startswith("HETATM")
            and l[17:20].strip().upper() == resname
            and (not chain_id or l[21] == chain_id)
        ]
        if not het_lines:
            het_lines = [l for l in lines if l.startswith("HETATM") and l[17:20].strip().upper() == resname]
        if not het_lines:
            return None, None, f"未在 PDB 中找到共晶配体 `{resname}`，请改用手动输入口袋中心坐标。"
        coords = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in het_lines])
        cx, cy, cz = np.round(coords.mean(axis=0), 3).tolist()

    rec_base = os.path.join(out_dir, "receptor_prep")
    cmd = [
        MEEKO_RECEPTOR_EXE,
        "--read_pdb", clean_pdb,
        "-o", rec_base,
        "-p", "-v",
        "--box_center", str(cx), str(cy), str(cz),
        "--box_size", str(box_size[0]), str(box_size[1]), str(box_size[2]),
        "-a", "--default_altloc", "A",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    rec_pdbqt = rec_base + ".pdbqt"
    box_txt = rec_base + ".box.txt"
    if res.returncode != 0 or not os.path.exists(rec_pdbqt):
        return None, None, f"受体准备失败：{res.stderr or res.stdout}"
    return rec_pdbqt, box_txt, None


tab1, tab2, tab3, tab4 = st.tabs([
    "🧬 Step 1: Mode B 生成 + Mode A 质检",
    "🎯 Step 2: Vina 靶点对接",
    "🔬 手动输入 SMILES 打分",
    "📂 上传 CSV 批量筛选",
])

with tab3:
    user_input = st.text_area(
        "输入格式：每行一个分子（支持 `名称,SMILES` 或直接写 `SMILES`）",
        value="",
        placeholder="例如：\nPropranolol,CC(C)NCC(O)COc1cccc2ccccc12\nIbuprofen,CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
        height=140,
    )

    if st.button("🚀 开始打分与评估", type="primary"):
        items = []
        for idx, line in enumerate(user_input.splitlines()):
            line = line.strip()
            if not line:
                continue
            if "," in line:
                parts = line.split(",", 1)
                items.append((parts[0].strip(), parts[1].strip()))
            else:
                items.append((f"Mol_{idx+1}", line))

        res_df, mols_map = score_molecules(items, logd_range[0], logd_range[1])
        st.subheader("📊 综合打分排序表")
        st.dataframe(res_df, width="stretch")

        if mols_map:
            st.subheader("🧬 2D 分子结构与核心指标卡片")
            cols = st.columns(min(4, len(mols_map)))
            for i, (_, row) in enumerate(res_df.iterrows()):
                mol = mols_map.get(row["Name"])
                if mol is None:
                    continue
                with cols[i % len(cols)]:
                    img = Draw.MolToImage(mol, size=(280, 220))
                    st.image(img, caption=f"{row['Name']} | MPO: {row['MPO_Score']}")
                    st.markdown(
                        f"- **Pred_LogD**: `{row['Pred_LogD']}` (cLogP: `{row['cLogP']}`)\n"
                        f"- **SA**: `{row['SA_Score']}` | **QED**: `{row['QED']}` | **TPSA**: `{row['TPSA']}`\n"
                        f"- **置信度**: `{row['Confidence']}` | **PAINS**: `{row['PAINS']}`"
                    )

with tab4:
    uploaded = st.file_uploader("上传包含 `SMILES`（或 `smiles`）列的 CSV 文件", type=["csv"])
    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        smi_col = next((c for c in raw_df.columns if c.lower() == "smiles"), None)
        if smi_col is None:
            st.error("未在 CSV 中找到 `SMILES` 或 `smiles` 列，请检查列名。")
        else:
            name_col = next((c for c in raw_df.columns if c.lower() in ("name", "id", "drug_id", "cmpd_chemblid")), None)
            items = [
                (str(row[name_col]) if name_col else f"Mol_{i+1}", row[smi_col])
                for i, row in raw_df.iterrows()
            ]
            with st.spinner(f"正在批量评估 {len(items)} 个分子..."):
                batch_res, _ = score_molecules(items, logd_range[0], logd_range[1])
            st.success(f"完成 {len(batch_res)} 个分子打分！")
            st.dataframe(batch_res, width="stretch")
            csv_bytes = batch_res.to_csv(index=False).encode("utf-8-sig")
            st.download_button("⬇️ 下载打分结果 CSV", data=csv_bytes, file_name="mpo_scored_molecules.csv", mime="text/csv")


with tab1:
    st.subheader("🧬 Step 1：输入先导分子 → REINVENT4 Mode B 定向生成 → Mode A 全量质检")
    c1, c2 = st.columns([2, 1])
    with c1:
        gen_mode = st.radio(
            "生成模式",
            ["Mol2Mol (围绕先导分子定向优化)", "De Novo (从头生成全新分子)"],
            horizontal=True,
        )
        pharm_mode = st.radio(
            "先导分子功能属性 / 优化方向（用于联动 Step 2 自动选择 Active / Inactive 受体）",
            ["通用 / 酶抑制剂", "Agonist (激动剂 -> 匹配 Active 态)", "Antagonist (拮抗剂 -> 匹配 Inactive 态)"],
            horizontal=True,
        )
        st.session_state["pharmacology_mode"] = pharm_mode
        seed_smiles = st.text_input(
            "先导化合物 SMILES（Mol2Mol 模式必填；De Novo 模式可忽略）",
            value="",
            placeholder="请输入先导化合物 SMILES，例如：C1CC2(CCC1CC(=O)O)CCN(CC2)C3=C(C=CC(=C3)OC(F)(F)F)Cl",
        )
        col_a, col_b = st.columns(2)
        with col_a:
            rl_steps = st.slider("RL 优化轮数 (Steps)", min_value=2, max_value=25, value=5, step=1)
        with col_b:
            rl_batch = st.selectbox("每轮生成数量 (Batch Size)", [16, 32, 64], index=1)
        enable_alerts = st.checkbox(
            "RL 阶段实时拦截 14 类 Brenk 反应性基团（生成后自动运行完整 480+ PAINS & 105 Brenk 体检）",
            value=True,
        )

    with c2:
        seed_mol = Chem.MolFromSmiles(seed_smiles.strip()) if seed_smiles.strip() else None
        if gen_mode.startswith("Mol2Mol"):
            if seed_mol is not None:
                st.image(Draw.MolToImage(seed_mol, size=(260, 190)), caption="当前种子分子 2D 结构")
            else:
                st.warning("当前 SMILES 无效，请检查输入。")

    if st.button("🚀 一键运行 Mode B 生成 + Mode A 质检", type="primary"):
        if not os.path.exists(REINVENT_EXE):
            st.error(f"未找到 REINVENT4 可执行文件：`{REINVENT_EXE}`")
        elif gen_mode.startswith("Mol2Mol") and seed_mol is None:
            st.error("Mol2Mol 模式需要有效的种子 SMILES。")
        else:
            ts = time.strftime("%Y%m%d_%H%M%S")
            run_dir = os.path.join(WEB_RUNS_DIR, f"rl_{ts}")
            os.makedirs(run_dir, exist_ok=True)
            mode_key = "Mol2Mol" if gen_mode.startswith("Mol2Mol") else "DeNovo"

            seed_path = os.path.join(run_dir, "seed.smi")
            if mode_key == "Mol2Mol":
                with open(seed_path, "w", encoding="utf-8") as f:
                    f.write(seed_smiles.strip() + "\n")

            toml_str = build_reinvent_toml(
                run_dir=run_dir,
                mode=mode_key,
                steps=rl_steps,
                batch_size=rl_batch,
                logd_low=logd_range[0],
                logd_high=logd_range[1],
                enable_reactive_alerts=enable_alerts,
                seed_smi_path=seed_path,
            )
            toml_path = os.path.join(run_dir, "config.toml")
            log_path = os.path.join(run_dir, "run.log")
            with open(toml_path, "w", encoding="utf-8") as f:
                f.write(toml_str)

            with st.spinner(f"正在运行 REINVENT4 {mode_key}（{rl_steps} 轮 × {rl_batch} 分子/轮），请稍候..."):
                t0 = time.time()
                proc = subprocess.run(
                    [REINVENT_EXE, "-l", log_path, toml_path],
                    capture_output=True,
                    text=True,
                )
                elapsed = time.time() - t0

            rl_csv = os.path.join(run_dir, "rl_out_1.csv")
            if proc.returncode != 0 or not os.path.exists(rl_csv):
                st.error(f"REINVENT4 运行失败（耗时 {elapsed:.1f}s）。")
                st.code((proc.stderr or proc.stdout)[-2000:])
            else:
                raw_rl = pd.read_csv(rl_csv)
                valid_rl = raw_rl[raw_rl["SMILES_state"] == 1].copy()
                valid_rl["canon_smiles"] = valid_rl["SMILES"].apply(
                    lambda s: Chem.CanonSmiles(s) if Chem.MolFromSmiles(s) else None
                )
                valid_rl = valid_rl.dropna(subset=["canon_smiles"]).sort_values("Score", ascending=False)
                dedup_rl = valid_rl.drop_duplicates(subset=["canon_smiles"]).reset_index(drop=True)

                items = [(f"Gen_{i+1}", row["canon_smiles"]) for i, row in dedup_rl.iterrows()]
                with st.spinner(f"Mode B 完成（耗时 {elapsed:.1f}s），正在用 Mode A 评估 {len(items)} 个去重分子..."):
                    scored_df, mols_map = score_molecules(items, logd_range[0], logd_range[1])

                st.session_state["modeb_modea_df"] = scored_df
                st.session_state["modeb_modea_mols"] = mols_map
                st.session_state["modeb_seed_smiles"] = seed_smiles.strip() if mode_key == "Mol2Mol" else ""
                st.session_state["modeb_elapsed"] = elapsed

    if "modeb_modea_df" in st.session_state:
        res_df = st.session_state["modeb_modea_df"]
        mols_map = st.session_state["modeb_modea_mols"]
        clean_df = res_df[(res_df["PAINS"] == "Clean") & (res_df["Alerts"] == "Clean")]
        in_logd = clean_df[
            (clean_df["Pred_LogD"] >= logd_range[0]) & (clean_df["Pred_LogD"] <= logd_range[1])
        ]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("去重有效分子", len(res_df))
        m2.metric("Clean 无警示分子", len(clean_df))
        m3.metric(f"命中 LogD [{logd_range[0]}, {logd_range[1]}]", len(in_logd))
        m4.metric("最高 MPO 综合分", f"{res_df['MPO_Score'].max():.3f}" if len(res_df) else "-")

        st.dataframe(res_df, width="stretch")
        st.download_button(
            "⬇️ 下载 Mode B + Mode A 质检结果 CSV",
            data=res_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="modeB_modeA_candidates.csv",
            mime="text/csv",
        )

        show_df = clean_df.head(12) if len(clean_df) else res_df.head(12)
        st.subheader("🖼️ Top 候选分子 2D 结构预览（已优先过滤 PAINS 与反应性基团）")
        grid_cols = st.columns(4)
        for i, (_, row) in enumerate(show_df.iterrows()):
            mol = mols_map.get(row["Name"])
            if mol is None:
                continue
            with grid_cols[i % 4]:
                st.image(Draw.MolToImage(mol, size=(260, 200)), caption=f"{row['Name']} | MPO: {row['MPO_Score']}")
                st.caption(
                    f"LogD: {row['Pred_LogD']} | SA: {row['SA_Score']} | QED: {row['QED']} | {row['Confidence']}"
                )


with tab2:
    st.subheader("🎯 Step 2：靶点受体准备 + AutoDock Vina 批量分子对接")

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**1️⃣ 选择待对接的小分子来源**")
        has_step1 = "modeb_modea_df" in st.session_state and len(st.session_state["modeb_modea_df"]) > 0
        src_options = (
            ["衔接 Step 1 (Mode B + Mode A) Clean Top 分子", "上传自定义 CSV (含 SMILES 列)"]
            if has_step1
            else ["上传自定义 CSV (含 SMILES 列)", "使用最近一次 Mol2Mol 示例结果"]
        )
        lig_source = st.radio("配体来源", src_options)

        uploaded_lig_csv = None
        if "上传自定义" in lig_source:
            uploaded_lig_csv = st.file_uploader("上传含 `SMILES` 列的 CSV", type=["csv"], key="vina_csv")

        top_n_dock = st.slider("对接 Top N 个分子", min_value=1, max_value=30, value=5, step=1)
        include_seed_ref = st.checkbox("附带种子分子作为对照基线（若存在）", value=True)
        enum_stereo = st.checkbox("枚举未指定手性异构体 (R)/(S) + Dimorphite-DL pH 7.4", value=True)
        exhaustiveness = st.selectbox("Vina 搜索精度 (Exhaustiveness，4 更快 / 8 更准)", [4, 8], index=1)

    with col_right:
        st.markdown("**2️⃣ 设置靶点受体与活性口袋**")
        rec_source = st.radio(
            "受体结构来源",
            [
                "按 GPCR 名称从 GPCRdb 自动匹配 (Agonist->Active / Antagonist->Inactive)",
                "输入 PDB 编号自动从 RCSB 下载",
                "上传本地 .pdb 文件",
            ],
        )
        pdb_id_input, uploaded_pdb = "", None
        chain_id, box_method, lig_resname = "A", "按共晶配体定中心", "IBP"
        cx, cy, cz, bx, by, bz = 13.008, 23.487, 25.256, 20.0, 20.0, 20.0

        if rec_source.startswith("按 GPCR 名称"):
            default_pharm = st.session_state.get("pharmacology_mode", "")
            default_idx = 1 if "Antagonist" in default_pharm else 0
            g_col1, g_col2 = st.columns([1.2, 1.3])
            with g_col1:
                gpcr_name = st.text_input(
                    "GPCR 基因/条目名（如 FFAR4、ADRB2、GLP1R、DRD2）",
                    value="",
                    placeholder="例如：FFAR4、ADRB2、GLP1R",
                )
            with g_col2:
                gpcr_intent = st.radio(
                    "目标功能方向",
                    ["Agonist (自动选 Active 激动态)", "Antagonist (自动选 Inactive 静息态)"],
                    index=default_idx,
                )
            target_state = "Active" if gpcr_intent.startswith("Agonist") else "Inactive"
            if ("衔接 Step 1" in lig_source) and (
                ("Agonist" in default_pharm and target_state == "Inactive")
                or ("Antagonist" in default_pharm and target_state == "Active")
            ):
                st.error(
                    f"⚠️ 方向冲突提醒：Step 1 设定为 `{default_pharm.split(' ')[0]}`，"
                    f"但 Step 2 当前选了 `{target_state}` 态受体，可能导致对接筛选方向相反！"
                )

            if st.button("🔍 从 GPCRdb 查询匹配构象"):
                hits, g_err = fetch_gpcrdb_structures(gpcr_name, target_state)
                af_info, af_err = fetch_gpcr_afdb_and_pocket(gpcr_name)
                if af_info:
                    st.session_state["gpcrdb_af_fallback"] = af_info
                else:
                    st.session_state.pop("gpcrdb_af_fallback", None)

                if g_err:
                    st.warning(g_err)
                    st.session_state.pop("gpcrdb_hits", None)
                else:
                    st.session_state["gpcrdb_hits"] = hits
                    st.success(f"找到 {len(hits)} 个 `{target_state}` 实验 PDB（已按有小分子配体+分辨率排序）！")

            hits = st.session_state.get("gpcrdb_hits", [])
            af_fb = st.session_state.get("gpcrdb_af_fallback")
            use_afdb_fallback = False

            options_list = [h["label"] for h in hits]
            if af_fb and af_fb.get("pdb_url"):
                options_list.append(
                    f"AlphaFold DB 兜底 ({af_fb['accession']}) | 自动正构口袋残基 {af_fb['pocket_resnums']}"
                )

            if options_list:
                sel_label = st.selectbox("选择受体结构（含 AlphaFold DB 自动兜底）", options_list)
                if sel_label.startswith("AlphaFold DB"):
                    use_afdb_fallback = True
                    chain_id = "A"
                    lig_resname = ""
                    st.info(
                        f"已启用 AlphaFold DB 自动兜底，并将在对接时自动按保守残基 `{af_fb['pocket_resnums']}` 计算正构口袋中心。"
                        f" 如需严格区分 `{target_state}` 构象，也可去 [GPCRdb 官网](https://gpcrdb.org/protein/{af_fb['entry']}/) 下载 AlphaFold-Multistate 模型后切到“上传本地 .pdb”。"
                    )
                else:
                    sel_hit = next(h for h in hits if h["label"] == sel_label)
                    pdb_id_input = sel_hit["pdb_code"]
                    chain_id = sel_hit["chain"]
                    lig_resname = sel_hit["lig_code"]
                    if not lig_resname:
                        if af_fb and af_fb.get("pocket_resnums"):
                            st.info(f"该实验 PDB 无小分子配体，将自动按 GPCRdb 正构口袋残基 `{af_fb['pocket_resnums']}` 计算中心！")
                        else:
                            st.warning("所选结构无小分子共晶配体，请改选带配体结构或切换到手动坐标。")
                            box_method = "手动输入坐标"
                            mc1, mc2, mc3 = st.columns(3)
                            cx = mc1.number_input("中心 X", value=0.0, format="%.3f")
                            cy = mc2.number_input("中心 Y", value=0.0, format="%.3f")
                            cz = mc3.number_input("中心 Z", value=0.0, format="%.3f")
            else:
                st.info("请输入 GPCR 名称并点击 **从 GPCRdb 查询匹配构象**。")

            bs1, bs2, bs3 = st.columns(3)
            bx = bs1.number_input("盒子大小 X (Å)", value=22.0, min_value=10.0, max_value=40.0)
            by = bs2.number_input("盒子大小 Y (Å)", value=22.0, min_value=10.0, max_value=40.0)
            bz = bs3.number_input("盒子大小 Z (Å)", value=22.0, min_value=10.0, max_value=40.0)

        else:
            if "PDB 编号" in rec_source:
                pdb_id_input = st.text_input(
                    "4 位 PDB ID（例如 8G59 或 4PH9）",
                    value="",
                    placeholder="例如：8G59",
                ).strip().upper()
            else:
                uploaded_pdb = st.file_uploader("上传蛋白 .pdb 文件（如 GPCRdb Multistate 模型）", type=["pdb"])

            c_a, c_b = st.columns(2)
            with c_a:
                chain_id = st.text_input(
                    "蛋白链 ID（如 R 或 A，留空表示全部）",
                    value="",
                    placeholder="如 R 或 A（留空表示全部）",
                ).strip()
            with c_b:
                box_method = st.radio(
                    "口袋定位方式",
                    ["按共晶配体定中心", "按 GPCR 名称自动定中心", "手动输入坐标"],
                    horizontal=True,
                )

            upload_gpcr_name = ""
            if box_method == "按共晶配体定中心":
                lig_resname = st.text_input(
                    "共晶配体三字母残基名（如 YN9 或 IBP）",
                    value="",
                    placeholder="如 YN9 或 IBP",
                ).strip()
            elif box_method == "按 GPCR 名称自动定中心":
                upload_gpcr_name = st.text_input(
                    "输入 GPCR 名称以自动定位正构口袋（如 FFAR4、GLP1R）",
                    value="",
                    placeholder="例如：FFAR4、GLP1R",
                ).strip()
            else:
                mc1, mc2, mc3 = st.columns(3)
                cx = mc1.number_input("中心 X", value=0.0, format="%.3f")
                cy = mc2.number_input("中心 Y", value=0.0, format="%.3f")
                cz = mc3.number_input("中心 Z", value=0.0, format="%.3f")

            bs1, bs2, bs3 = st.columns(3)
            bx = bs1.number_input("盒子大小 X (Å)", value=20.0, min_value=10.0, max_value=40.0)
            by = bs2.number_input("盒子大小 Y (Å)", value=20.0, min_value=10.0, max_value=40.0)
            bz = bs3.number_input("盒子大小 Z (Å)", value=20.0, min_value=10.0, max_value=40.0)

    if st.button("🎯 开始 AutoDock Vina 批量对接", type="primary"):
        if not os.path.exists(VINA_EXE):
            st.error(f"未找到 Vina 可执行文件：`{VINA_EXE}`")
        else:
            # 1) 组装待对接分子表
            cand_df = None
            if "衔接 Step 1" in lig_source and has_step1:
                s1_df = st.session_state["modeb_modea_df"].copy()
                clean_s1 = s1_df[(s1_df["PAINS"] == "Clean") & (s1_df["Alerts"] == "Clean")]
                cand_df = (clean_s1 if len(clean_s1) else s1_df).head(top_n_dock).copy()
            elif "最近一次 Mol2Mol 示例" in lig_source:
                demo_csv = os.path.join(BASE_DIR, "outputs", "mol2mol_modeB_1.csv")
                if os.path.exists(demo_csv):
                    raw_d = pd.read_csv(demo_csv)
                    v_d = raw_d[raw_d["SMILES_state"] == 1].sort_values("Score", ascending=False)
                    items_d = [(f"Demo_{i+1}", r["SMILES"]) for i, (_, r) in enumerate(v_d.drop_duplicates("SMILES").head(top_n_dock).iterrows())]
                    cand_df, _ = score_molecules(items_d, logd_range[0], logd_range[1])
                else:
                    st.error("未找到示例文件 `outputs/mol2mol_modeB_1.csv`，请先运行 Step 1 或上传 CSV。")
            elif uploaded_lig_csv is not None:
                raw_u = pd.read_csv(uploaded_lig_csv)
                smi_c = next((c for c in raw_u.columns if c.lower() == "smiles"), None)
                if smi_c is None:
                    st.error("上传的 CSV 中未找到 `SMILES` 列。")
                else:
                    name_c = next((c for c in raw_u.columns if c.lower() in ("name", "id")), None)
                    items_u = [
                        (str(r[name_c]) if name_c else f"Lig_{i+1}", r[smi_c])
                        for i, (_, r) in enumerate(raw_u.head(top_n_dock).iterrows())
                    ]
                    cand_df, _ = score_molecules(items_u, logd_range[0], logd_range[1])
            else:
                st.error("请先上传含 `SMILES` 列的 CSV，或先运行 Step 1。")

            if cand_df is not None and len(cand_df) > 0:
                if include_seed_ref and st.session_state.get("modeb_seed_smiles"):
                    seed_smi = st.session_state["modeb_seed_smiles"]
                    seed_scored, _ = score_molecules([("Seed_Ref", seed_smi)], logd_range[0], logd_range[1])
                    cand_df = pd.concat([seed_scored, cand_df], ignore_index=True)

                ts_v = time.strftime("%Y%m%d_%H%M%S")
                vina_dir = os.path.join(WEB_RUNS_DIR, f"vina_{ts_v}")
                pose_dir = os.path.join(vina_dir, "poses")
                os.makedirs(pose_dir, exist_ok=True)

                # 2) 准备受体
                rec_pdbqt, box_txt, rec_err = None, None, None
                pdb_local = os.path.join(vina_dir, "input_receptor.pdb")
                auto_center = None
                if rec_source.startswith("按 GPCR 名称") and use_afdb_fallback:
                    af_fb = st.session_state.get("gpcrdb_af_fallback") or {}
                    af_url = af_fb.get("pdb_url", "")
                    if not af_url:
                        rec_err = "未获取到 AlphaFold DB 下载地址，请先点击查询。"
                    else:
                        with st.spinner(f"正在从 AlphaFold DB 下载 {af_fb['accession']} 结构..."):
                            try:
                                urllib.request.urlretrieve(af_url, pdb_local)
                            except Exception as ex:
                                rec_err = f"AlphaFold DB 下载失败：{ex}"
                        if rec_err is None:
                            auto_center = compute_pocket_center_from_resnums(
                                pdb_local, chain_id, af_fb.get("pocket_resnums", [])
                            )
                            if auto_center is None:
                                rec_err = "未能从 AlphaFold 结构中提取正构口袋残基坐标，请改用手动坐标。"
                            else:
                                st.info(f"已自动计算 `{af_fb['entry']}` 正构口袋中心：`{auto_center}`")
                elif "PDB 编号" in rec_source or rec_source.startswith("按 GPCR 名称"):
                    if not re.match(r"^[0-9A-Za-z]{4}$", pdb_id_input):
                        rec_err = "请先输入合法的 4 位 PDB ID，或点击“从 GPCRdb 查询匹配构象”选择结构。"
                    else:
                        with st.spinner(f"正在从 RCSB 下载 {pdb_id_input}.pdb 并准备受体..."):
                            try:
                                urllib.request.urlretrieve(
                                    f"https://files.rcsb.org/download/{pdb_id_input}.pdb", pdb_local
                                )
                            except Exception as ex:
                                rec_err = f"RCSB 下载失败：{ex}"
                        if rec_err is None and not lig_resname:
                            af_fb = st.session_state.get("gpcrdb_af_fallback") or {}
                            auto_center = compute_pocket_center_from_resnums(
                                pdb_local, chain_id, af_fb.get("pocket_resnums", [])
                            )
                            if auto_center is None:
                                rec_err = "该结构无小分子配体且未能自动计算口袋中心，请改用手动坐标。"
                            else:
                                st.info(f"已自动计算无配体实验结构正构口袋中心：`{auto_center}`")
                else:
                    if uploaded_pdb is None:
                        rec_err = "请上传蛋白 `.pdb` 文件。"
                    else:
                        with open(pdb_local, "wb") as f:
                            f.write(uploaded_pdb.getbuffer())
                        if box_method == "按 GPCR 名称自动定中心":
                            af_info_u, af_err_u = fetch_gpcr_afdb_and_pocket(upload_gpcr_name)
                            if af_err_u or not af_info_u:
                                rec_err = af_err_u or "无法查询 GPCR 口袋残基。"
                            else:
                                auto_center = compute_pocket_center_from_resnums(
                                    pdb_local, chain_id, af_info_u.get("pocket_resnums", [])
                                )
                                if auto_center is None:
                                    rec_err = "未能在上传的 PDB 中匹配到正构口袋残基，请检查链 ID 或改用手动坐标。"
                                else:
                                    st.info(f"已自动计算上传 PDB 的正构口袋中心：`{auto_center}`")

                if rec_err is None:
                    manual_c = auto_center if auto_center is not None else ((cx, cy, cz) if box_method == "手动输入坐标" else None)
                    with st.spinner("正在用 Meeko 处理受体结构与对接盒子..."):
                        rec_pdbqt, box_txt, rec_err = prepare_receptor_for_web(
                            pdb_local,
                            chain_id=chain_id,
                            out_dir=vina_dir,
                            ligand_resname=lig_resname,
                            manual_center=manual_c,
                            box_size=(bx, by, bz),
                        )

                if rec_err:
                    st.error(rec_err)
                else:
                    # 3) 批量对接（含手性枚举 + Dimorphite-DL pH 7.4 质子化）
                    prog = st.progress(0.0, text="正在初始化 Vina 对接...")
                    affinities, statuses, pose_paths, best_isos, n_vars = [], [], [], [], []
                    total = len(cand_df)
                    for idx, (_, row) in enumerate(cand_df.iterrows()):
                        name = str(row["Name"])
                        smi = str(row["SMILES"])
                        prog.progress(idx / total, text=f"正在对接 ({idx+1}/{total})：{name}")
                        aff, best_smi, p_out, n_v, status = dock_with_stereoisomers(
                            VINA_EXE,
                            rec_pdbqt,
                            box_txt,
                            smi,
                            pose_dir,
                            name,
                            exhaustiveness=exhaustiveness,
                            enumerate_stereo=enum_stereo,
                        )
                        affinities.append(aff)
                        best_isos.append(best_smi)
                        pose_paths.append(p_out)
                        n_vars.append(n_v)
                        statuses.append(status)

                    prog.progress(1.0, text="全部对接完成！")
                    cand_df["Vina_Affinity_kcal_mol"] = affinities
                    cand_df["Docked_pH74_Isomer"] = best_isos
                    cand_df["Variants_Tested"] = n_vars
                    cand_df["Dock_Status"] = statuses
                    cand_df["Pose_File"] = pose_paths
                    cand_df = cand_df.sort_values("Vina_Affinity_kcal_mol", ascending=True, na_position="last").reset_index(drop=True)
                    st.session_state["vina_res_df"] = cand_df

    if "vina_res_df" in st.session_state:
        v_df = st.session_state["vina_res_df"]
        st.success("Vina 批量对接完成！数值越负代表结合亲和力越强。")
        st.dataframe(v_df, width="stretch")
        st.download_button(
            "⬇️ 下载最终对接结果 CSV",
            data=v_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="vina_docked_results.csv",
            mime="text/csv",
        )

        ok_all = v_df[v_df["Dock_Status"] == "OK"].reset_index(drop=True)
        ok_v = ok_all.head(8)
        if len(ok_v):
            st.subheader("🏆 Top 对接命中分子 2D 结构与综合指标")
            v_cols = st.columns(4)
            for i, (_, row) in enumerate(ok_v.iterrows()):
                mol = Chem.MolFromSmiles(str(row["SMILES"]))
                if mol is None:
                    continue
                with v_cols[i % 4]:
                    st.image(
                        Draw.MolToImage(mol, size=(260, 200)),
                        caption=f"{row['Name']} | Vina: {row['Vina_Affinity_kcal_mol']} kcal/mol",
                    )
                    st.caption(f"LogD: {row['Pred_LogD']} | MPO: {row['MPO_Score']} | {row['Confidence']}")

        if len(ok_all):
            st.markdown("---")
            st.subheader("🧬 3D 结合构象交互式查看（按需渲染防卡顿）")
            max_3d = min(5, len(ok_all))
            c3d_1, c3d_2 = st.columns([2, 1])
            with c3d_1:
                n_3d = st.slider(
                    "选择要生成的 3D 结合构象数量（按 Vina 亲和力排名 Top N）",
                    min_value=1,
                    max_value=max_3d,
                    value=1,
                    help="每次最多渲染 5 个分子的 3D 口袋复合物，避免同时加载过多 3D 画布导致浏览器卡顿。",
                )
            with c3d_2:
                custom_pick = st.multiselect(
                    "或手动指定特定分子（留空则按 Top N）",
                    options=ok_all["Name"].tolist(),
                    max_selections=5,
                )

            if st.button("🚀 生成选定分子的 3D 结合构象", type="primary"):
                st.session_state["show_3d_names"] = custom_pick if custom_pick else ok_all.head(n_3d)["Name"].tolist()

            show_names = st.session_state.get("show_3d_names", [])
            if show_names:
                sel_rows = ok_all[ok_all["Name"].isin(show_names)].head(5)
                for idx_3d, (_, r3) in enumerate(sel_rows.iterrows()):
                    pose_path = str(r3.get("Pose_File", ""))
                    rec_clean = os.path.join(os.path.dirname(os.path.dirname(pose_path)), "receptor_clean.pdb")
                    if not os.path.exists(rec_clean):
                        rec_clean = os.path.join(os.path.dirname(pose_path), "receptor_clean.pdb")
                    if os.path.exists(pose_path) and os.path.exists(rec_clean):
                        with open(rec_clean, "r", encoding="utf-8", errors="ignore") as rf:
                            rec_pdb_str = rf.read()
                        lig_pdb_str = pdbqt_model1_to_pdb(pose_path)
                        st.markdown(
                            f"**{r3['Name']}** · Vina: `{r3['Vina_Affinity_kcal_mol']} kcal/mol` · "
                            f"LogD: `{r3['Pred_LogD']}` · 最优异构体: `{r3['Docked_pH74_Isomer']}`"
                        )
                        components.html(render_3d_complex_html(rec_pdb_str, lig_pdb_str, f"viewer_{idx_3d}"), height=465)
                        complex_pdb = rec_pdb_str.rstrip() + "\n" + lig_pdb_str
                        st.download_button(
                            f"⬇️ 下载 {r3['Name']} 3D 复合物 (.pdb，可用 PyMOL 打开)",
                            data=complex_pdb.encode("utf-8"),
                            file_name=f"{r3['Name']}_complex.pdb",
                            mime="chemical/x-pdb",
                            key=f"dl_3d_{idx_3d}_{r3['Name']}",
                        )
                    else:
                        st.warning(f"{r3['Name']} 未找到对应的 receptor_clean.pdb 或 Pose 文件。")

