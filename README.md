# LogD-Guard: End-to-End GPCR AIDD Workbench (Hybrid pH 7.4 LogD × REINVENT 4 × GPCRdb × AutoDock Vina)

**LogD-Guard** is an end-to-end, CPU-friendly local AI-driven drug discovery (AIDD) workbench built on the **AstraZeneca Lipophilicity dataset (4,200 experimental pH 7.4 compounds, ChEMBL3301361)**. It combines **dual-engine pH 7.4 LogD prediction (`Hybrid R² = 0.719` on 80/20 Scaffold Split)**, **REINVENT 4 reinforcement learning (De Novo & Mol2Mol)**, **PAINS / BRENK / Applicability Domain triage**, **GPCRdb Active/Inactive conformation matching**, **pH 7.4 & `(R)/(S)` stereoisomer-aware AutoDock Vina docking**, and an **on-demand interactive 3D binding pose viewer** inside a **4-tab Streamlit web application**.

![LogD-Guard AIDD Workflow](./outputs/LogD_Guard_AIDD_Workflow_EN.png)

---

## 1. Key Scientific & Engineering Highlights

### 1.1 Why `cLogP` Cannot Replace Physiological `LogD (pH 7.4)`
Across 4,200 AstraZeneca compounds, neutral-assumption `cLogP` exhibits severe systematic bias on ionizable molecules (e.g., Ibuprofen `cLogP ≈ 3.07` vs. `Exp_LogD ≈ 0.51`; GPR120 agonist CpdA `cLogP = 5.49` vs. `Pred_LogD ≈ 2.89`):

| Ionization Class | Count | Mean `cLogP` | Mean `Exp_LogD` (pH 7.4) | Mean Bias | MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Acidic (Carboxylic Acid / Tetrazole)** | 358 | 4.10 | **0.97** | **+3.13** | **3.14** |
| **Zwitterionic (Acid + Aliphatic Amine)** | 148 | 3.89 | **1.26** | **+2.63** | **2.77** |
| **Basic (Aliphatic Amine)** | 1,437 | 3.46 | **2.05** | **+1.42** | **1.50** |
| **Weakly Acidic (Sulfonamide)** | 259 | 2.96 | **1.78** | **+1.17** | **1.41** |
| **Neutral / Other** | 1,998 | 3.00 | **2.62** | **+0.37** | **0.75** |

![Ionization Bias Analysis](./outputs/day2_ionization_bias.png)

---

### 1.2 Three-Step Model Evolution on 80/20 Murcko Scaffold Split (`Test = 840` Unseen Scaffolds)
Every model iteration was benchmarked on the **exact same 80/20 Murcko Scaffold Split** (zero scaffold overlap between training and test sets):

| Model Version | Features / Architecture | MAE ↓ | RMSE ↓ | $R^2$ ↑ | Role in Pipeline |
| :--- | :--- | :---: | :---: | :---: | :--- |
| V1 Baseline | RF150 (2048 Morgan FP only) | 0.749 | 0.966 | 0.356 | Deprecated |
| V2 Baseline | RF150 (2048 Morgan + 8 descriptors) | 0.572 | 0.761 | 0.600 | Deprecated |
| **V3 Ensemble** | `0.45 LightGBM + 0.45 XGBoost + 0.10 RF150` (2,242 dims: 2048 Count Morgan + 167 MACCS + 27 `Dimorphite-DL` pH 7.4 / physchem) | 0.520 | 0.691 | **0.670** | **Mode B RL** (millisecond scoring) |
| **Chemprop 2.3.1** | 2D Graph D-MPNN (30 epochs, 409K params) | 0.485 | 0.655 | **0.704** | Graph neural network component |
| **Hybrid (Latest)** | **`0.70 Chemprop D-MPNN + 0.30 V3 Ensemble`** (out-of-sample) | **0.475** | **0.638** | **0.719** | **Mode A / Web UI** high-accuracy rescoring |

---

### 1.3 Dual-Speed Closed-Loop + GPCRdb & Chiral-Aware 3D Docking
All workflows run locally on a standard CPU-only laptop (Intel Core i7-1365U, 32 GB RAM, no discrete GPU):

- **Mode B (REINVENT 4 RL Generation)**: Uses millisecond **V3 Ensemble (`R² = 0.670`)** + **14 core Brenk SMARTS** (`CustomAlerts`) to block reactive warheads (acyl/alkyl halides, peroxides, Michael acceptors, etc.) in real time during RL.
- **Mode A (Post-RL Audit)**: Deduplicates canonical SMILES, rescores with **Hybrid (`0.70 Chemprop + 0.30 V3`, `R² = 0.719`)**, and enforces full **480+ PAINS**, **105 BRENK**, training-set **`Max_Sim` Applicability Domain**, and 150-tree **`Std`** uncertainty gating.
- **Step 2 (GPCRdb + AutoDock Vina 3D Docking)**:
  - **GPCRdb Integration**: Queries `Active` (Agonist) / `Inactive` (Antagonist) experimental structures by resolution & co-crystal ligand, with **AlphaFold DB fallback** and **Ballesteros-Weinstein (`3.32, 5.42, 6.48, 6.55, 7.39`)** automatic orthosteric pocket centering, plus a Step 1↔Step 2 **Agonist/Antagonist mismatch warning**.
  - **Chemical Rigor**: Runs `Dimorphite-DL` (pH 7.4 protonation) and `EnumerateStereoisomers` for unassigned `(R)/(S)` chiral centers, reporting the best-scoring `Docked_pH74_Isomer` and `.pdbqt` pose.
  - **Interactive 3D Viewer**: On-demand `3Dmol.js` complex viewer (capped at Top 1–5 to prevent browser lag) with 5 Å pocket residue sticks/labels and one-click `.pdb` complex download for **PyMOL**.

#### Verified GPR120 (`FFAR4_HUMAN`, PDB: `8G59`, 2.64 Å Active) Case Study
- **De Novo RL (10 steps, zero seed ligand)**: `315 / 320` valid & unique molecules (`98.4%`), peaking at `48.4%` target LogD hit rate; blind docking against `8G59` yielded **`DeNovo_Gen48`** (`Hyb_LogD = 2.86, QED = 0.93, SA = 3.16, MPO = 0.986, Vina = -9.271 kcal/mol`).
- **Mol2Mol Lead Optimization (seeded with GPR120 Agonist `CpdA`, 10 steps)**: Raised `LogD ∈ [1.0, 2.8]` hit rate from `41.9%` (Step 1) to **`69.0%`** (Step 5), producing **`Gen_233`** (`Hyb_LogD = 1.93, QED = 0.86, SA = 2.91, MPO = 0.973, Vina = -9.680 kcal/mol`) and **`Gen_37`** (`QED = 0.90, MPO = 0.981, Vina = -9.456 kcal/mol`, demonstrating **`1.29 kcal/mol`** stereoselectivity between enantiomers).

---

## 2. Repository Structure

```text
├── app.py                              # 4-tab Streamlit Web Workbench (Mode B -> Mode A -> GPCRdb + Vina + 3Dmol)
├── launch_web.py                       # Smart local web launcher
├── featurizer.py                       # V2 & V3 featurizers (2048 Count Morgan + 167 MACCS + 27 Dimorphite pH 7.4)
├── train_logd_v3_ensemble.py           # Train V3 Ensemble (LGB + XGB + RF150) -> models/logd_v3_bundle.pkl
├── train_logd_chemprop_prod.py         # Train production Chemprop D-MPNN -> models/logd_chemprop_prod.ckpt
├── benchmark_chemprop_step3.py         # 80/20 Scaffold Split Chemprop benchmark
├── chemprop_predict_cli.py             # Subprocess JSON inference bridge for Chemprop
├── reinvent_logd_scorer.py             # REINVENT4 ExternalProcess JSON scoring plugin (V3 Ensemble)
├── dock_vina_batch.py                  # Dimorphite-DL + (R)/(S) stereoisomer enumeration + AutoDock Vina runner
├── day1_rdkit_admet.py                 # AstraZeneca dataset download, Lipinski Ro5 & PAINS scan
├── day2_error_analysis.py              # Quantitative cLogP vs. Exp_LogD ionization bias analysis
├── day3_qsar_scaffold_split.py         # V1 Random vs. Scaffold Split benchmark
├── day3_v2_hybrid_uncertainty.py       # V2 RF training & uncertainty calibration
├── predict_logd_v2.py                  # CLI batch MPO scoring
├── generate_ppt_report_v2.py           # Automated 13-slide PowerPoint workflow report generator
├── reinvent4_modeB_demo.toml           # REINVENT4 De Novo Mode B RL configuration
├── reinvent4_mol2mol_modeB.toml        # REINVENT4 Mol2Mol Mode B RL configuration
├── seed_lead.smi                       # Sample seed SMILES
├── requirements.txt
└── outputs/                            # Figures, workflow diagram & benchmark CSVs
```

---

## 3. Quick Start

### 3.1 Environment Setup & Model Training
```bash
pip install -r requirements.txt

# 1. Fetch AstraZeneca dataset and run PAINS / Ro5 profiling
python day1_rdkit_admet.py

# 2. Train V3 Ensemble -> models/logd_v3_bundle.pkl
python train_logd_v3_ensemble.py

# 3. (Optional, in .venv_reinvent with chemprop) Train Chemprop D-MPNN -> models/logd_chemprop_prod.ckpt
python train_logd_chemprop_prod.py
```

### 3.2 Launch the 4-Tab Streamlit Web Workbench
```bash
streamlit run app.py
```
1. **Tab 1 (Step 1: Mode B + Mode A)**: Choose `Mol2Mol` or `De Novo`, select `Agonist / Antagonist / General`, run REINVENT 4 RL with V3 + 14-SMARTS Brenk alerts, automatically audit with Hybrid (`R² = 0.719`), 480+ PAINS, 105 BRENK, and AD confidence.
2. **Tab 2 (Step 2: GPCRdb + AutoDock Vina Docking)**: Query `GPCRdb` for `Active`/`Inactive` structures (with AlphaFold DB + Ballesteros-Weinstein fallback), dock with `Dimorphite-DL` pH 7.4 + `(R)/(S)` enumeration, and inspect Top 1–5 3D binding poses interactively or export `.pdb` for PyMOL.
3. **Tab 3 & 4 (Manual SMILES Scorer & Batch CSV Triage)**: Instant Hybrid/V3 MPO evaluation for arbitrary molecules or external CSV libraries.

---

## 4. Limitations & Roadmap
* **Applicability Domain**: Trained on 4,200 oral drug-like small molecules; beyond-Rule-of-5 (bRo5) macrocycles/peptides or novel scaffolds trigger `Low (Out-of-Domain)` warnings via `Std` and `Max_Sim`.
* **Next Steps**: Multi-target counter-screening (hERG, CYP, off-target GPCRs), automated `ProLIF` 3D interaction fingerprinting, and wet-lab active learning feedback loops.
