# LogD-Guard: End-to-End AIDD Pipeline (pH 7.4 LogD QSAR × REINVENT 4 RL × AutoDock Vina)

**LogD-Guard** is an end-to-end, local AI-driven drug discovery (AIDD) workbench built on the public **AstraZeneca Lipophilicity dataset (4,200 experimental compounds, ChEMBL3301361)**. It integrates **pH 7.4 LogD QSAR modeling, Scaffold Split generalization benchmarks, closed-loop REINVENT 4 reinforcement learning (De Novo & Mol2Mol), PAINS + BRENK + Applicability Domain (AD) triage (Mode A)**, and **Dimorphite-DL + stereoisomer enumeration + AutoDock Vina 3D docking** into a **4-tab Streamlit web application**.

![LogD-Guard AIDD Workflow](./outputs/LogD_Guard_AIDD_Workflow_EN.png)

---

## 1. Key Scientific & Engineering Findings

### 1.1 Why `cLogP` Cannot Replace Physiological `LogD (pH 7.4)`
Using RDKit SMARTS ionization classification across 4,200 AstraZeneca compounds, we quantified the systematic bias of neutral-assumption `cLogP`:

| Ionization Class | Count | Mean `cLogP` | Mean `Exp_LogD` (pH 7.4) | Mean Bias | MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Acidic (Carboxylic Acid / Tetrazole)** | 358 | 4.10 | **0.97** | **+3.13** | **3.14** |
| **Zwitterionic (Acid + Aliphatic Amine)** | 148 | 3.89 | **1.26** | **+2.63** | **2.77** |
| **Basic (Aliphatic Amine)** | 1,437 | 3.46 | **2.05** | **+1.42** | **1.50** |
| **Weakly Acidic (Sulfonamide)** | 259 | 2.96 | **1.78** | **+1.17** | **1.41** |
| **Neutral / Other** | 1,998 | 3.00 | **2.62** | **+0.37** | **0.75** |

![Ionization Bias Analysis](./outputs/day2_ionization_bias.png)

Even within a curated pharmaceutical compound collection, RDKit PAINS filters flagged **174 / 4,200 (4.1%)** potential pan-assay interference substructures (e.g., `anil_di_alk_A`, `indol_3yl_alk`, `imine_one_A`, `catechol_A`), underscoring the need for automated structural alert gating.

---

### 1.2 Hybrid Featurization + Rigorous Scaffold Split Validation
To evaluate true cross-scaffold generalization, we used an **80/20 Murcko Scaffold Split** (ensuring zero scaffold overlap between train and test sets) and compared V1 (2048-bit Morgan fingerprints) against V2 (2048-bit Morgan + 8 physicochemical & ionization descriptors):

| Model Version | Split Strategy | MAE | RMSE | $R^2$ | Baseline `cLogP` (RMSE) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| V1 (Morgan FP only) | Random Split | 0.617 | 0.827 | 0.537 | 1.853 |
| V1 (Morgan FP only) | Scaffold Split | 0.749 | 0.966 | 0.356 | 1.764 |
| **V2 (Hybrid + Uncertainty)** | Random Split | **0.490** | **0.673** | **0.694** | 1.853 |
| **V2 (Hybrid + Uncertainty)** | **Scaffold Split** | **0.572** | **0.761** | **0.600** | 1.764 (**-57%**) |

![V2 Hybrid Features & Uncertainty](./outputs/day3_v2_hybrid_uncertainty.png)

---

### 1.3 Closed-Loop Mode B RL → Mode A Audit → AutoDock Vina 3D Docking
All closed-loop experiments were verified locally on a CPU-only laptop (Intel Core i7-1365U, 32 GB RAM, no discrete GPU):

- **REINVENT 4 De Novo RL (20 steps, `batch_size = 32`)**: Generated `640` SMILES (`98.0%` RDKit-valid), reaching **`68.75%`** hit rate in `LogD ∈ [1.0, 3.0]` at Step 18 and Top MPO **`0.981`** (`LogD = 1.99, SA = 2.18, QED = 0.930`).
- **REINVENT 4 Mol2Mol Lead Optimization (seeded with `(S)-Ibuprofen`, 10 steps)**: Raised `LogD ∈ [1.0, 3.0]` hit rate from `15.6%` (Step 1) to **`40.6%`** (Step 10) with Top MPO **`0.951`** (rediscovering `-COOH → -CONH₂` bioisosteric replacement and biphenyl-propionic acid analogs).
- **Mode A Post-Generation Audit**: Enforces full **480+ PAINS** and **105 BRENK** structural alerts, training-set `Max_Sim` applicability domain, and 150-tree `Std` uncertainty scoring—catching reactive acyl/alkyl halides.
- **AutoDock Vina 3D Docking (COX-2, PDB: `4PH9`)**: Combines `Dimorphite-DL` (pH 7.4 protonation) and unassigned `(R)/(S)` stereoisomer enumeration; Top candidates achieved **`-8.587 kcal/mol`** vs. `-7.475 kcal/mol` for `(S)-Ibuprofen`.

---

## 2. Repository Structure

```text
├── day1_rdkit_admet.py                 # Public dataset download, Lipinski Ro5 & PAINS scan
├── day2_error_analysis.py              # Quantitative cLogP vs. Exp_LogD ionization bias analysis
├── featurizer.py                       # Unified hybrid featurizer (2048 Morgan + 8 descriptors)
├── day3_qsar_scaffold_split.py         # V1 Random vs. Scaffold Split benchmark
├── day3_v2_hybrid_uncertainty.py       # V2 hybrid RF training, AD/uncertainty calibration & bundle export
├── predict_logd_v2.py                  # CLI batch MPO scoring (LogD + SA + QED + AD confidence)
├── reinvent_logd_scorer.py             # REINVENT4 ExternalProcess JSON scoring plugin
├── reinvent4_modeB_demo.toml           # REINVENT4 De Novo Mode B 20-step RL configuration
├── reinvent4_mol2mol_modeB.toml        # REINVENT4 Mol2Mol Mode B lead-optimization configuration
├── seed_lead.smi                       # Seed SMILES for Mol2Mol (Ibuprofen)
├── dock_vina_batch.py                  # Dimorphite-DL + stereoisomer enumeration + AutoDock Vina batch docking
├── app.py                              # 4-tab Streamlit Web Workbench (Mode B -> Mode A -> Vina)
├── launch_web.py                       # Smart local web launcher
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

# 2. Run ionization bias analysis
python day2_error_analysis.py

# 3. Train V2 hybrid RF model and export models/logd_rf_v2_bundle.pkl
python day3_v2_hybrid_uncertainty.py
```

### 3.2 Launch the Integrated Streamlit Web Workbench
```bash
streamlit run app.py
```
The web UI provides 4 tabs:
1. **Step 1 (Mode B + Mode A)**: Input a seed SMILES (or choose De Novo), run REINVENT 4 RL with real-time `LogD-Guard` + Brenk alerts, automatically execute full Mode A triage (480+ PAINS, 105 BRENK, AD/confidence), preview 2D structures, and download CSVs.
2. **Step 2 (AutoDock Vina Docking)**: Seamlessly dock Step 1 clean candidates (or custom CSVs) against an RCSB PDB ID or uploaded `.pdb` receptor with `Dimorphite-DL` pH 7.4 protonation and `(R)/(S)` stereoisomer enumeration.
3. **Interactive SMILES Scorer** & **Batch CSV Triage**: Rapid MPO evaluation for arbitrary external libraries.

### 3.3 CLI Execution (REINVENT4 Mode B & Vina)
```bash
# 1. Run Mol2Mol Mode B RL (requires REINVENT4 in an isolated venv)
.venv_reinvent\Scripts\reinvent.exe -l outputs\mol2mol_modeB.log reinvent4_mol2mol_modeB.toml

# 2. Batch-dock Top 10 candidates into COX-2 (4PH9)
python dock_vina_batch.py --top_n 10 --exhaustiveness 8
```

---

## 4. Limitations & Roadmap
* **Applicability Domain**: Trained on 4,200 oral drug-like small molecules; beyond-Rule-of-5 (bRo5) macrocycles/peptides or novel scaffolds trigger `Low (Out-of-Domain)` warnings via 150-tree variance (`Std`) and training-set Tanimoto similarity (`Max_Sim`).
* **Next Steps**: Add target-specific selectivity/off-target QSAR plugins (e.g., hERG, CYP, COX-1 counter-docking), 3D interaction fingerprint checks (`ProLIF`), and active-learning updates from wet-lab `LogD` / `IC50` measurements.
