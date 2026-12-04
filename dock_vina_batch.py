import argparse
import os
import re
import subprocess
import sys
import tempfile
import time

import pandas as pd
from dimorphite_dl import protonate_smiles
from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(BASE_DIR, "outputs", "mol2mol_modeB_1.csv")
DEFAULT_RECEPTOR = os.path.join(BASE_DIR, "data", "4PH9_receptor.pdbqt")
DEFAULT_BOX = os.path.join(BASE_DIR, "data", "4PH9_receptor.box.txt")
DEFAULT_VINA = os.path.join(BASE_DIR, "tools", "vina_1.2.7_win.exe")
DEFAULT_OUT_CSV = os.path.join(BASE_DIR, "outputs", "mol2mol_top10_docked.csv")
DEFAULT_POSE_DIR = os.path.join(BASE_DIR, "outputs", "docked_poses")


def enumerate_ph74_isomers(smiles: str, enumerate_stereo: bool = True, max_isomers: int = 4, max_prot: int = 2):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []

    if enumerate_stereo:
        opts = StereoEnumerationOptions(tryEmbedding=False, onlyUnassigned=True, maxIsomers=max_isomers, unique=True)
        isomers = list(EnumerateStereoisomers(mol, options=opts)) or [mol]
    else:
        isomers = [mol]

    variants = []
    seen = set()
    for iso in isomers:
        iso_smi = Chem.MolToSmiles(iso, isomericSmiles=True)
        try:
            prot_list = protonate_smiles(iso_smi, ph_min=7.4, ph_max=7.4, max_variants=max_prot)
        except Exception:
            prot_list = []
        if not prot_list:
            prot_list = [iso_smi]
        for ps in prot_list:
            pm = Chem.MolFromSmiles(ps)
            if pm is not None:
                cs = Chem.MolToSmiles(pm, isomericSmiles=True)
                if cs not in seen:
                    seen.add(cs)
                    variants.append(cs)
    return variants


def prepare_ph74_3d(smiles: str, apply_protonation: bool = True):
    target_smi = smiles
    if apply_protonation:
        try:
            prot_list = protonate_smiles(smiles, ph_min=7.4, ph_max=7.4, max_variants=1)
            if prot_list:
                target_smi = prot_list[0]
        except Exception:
            pass

    mol = Chem.MolFromSmiles(target_smi)
    if mol is None:
        return None, "Invalid SMILES"

    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    rc = AllChem.EmbedMolecule(mol_h, params)
    if rc != 0:
        rc = AllChem.EmbedMolecule(mol_h, AllChem.ETKDG())
        if rc != 0:
            return None, "3D embedding failed"

    try:
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=300)
    except Exception:
        AllChem.UFFOptimizeMolecule(mol_h, maxIters=300)

    prep = MoleculePreparation()
    mol_setups = prep.prepare(mol_h)
    pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(mol_setups[0])
    if not is_ok:
        return None, f"Meeko PDBQT failed: {err}"
    return pdbqt_str, None


def parse_vina_best_affinity(stdout: str):
    # 匹配 Vina 输出表格第 1 名: "   1       -7.476          0          0"
    m = re.search(r"^\s*1\s+(-?\d+(?:\.\d+)?)\s+", stdout, re.MULTILINE)
    return float(m.group(1)) if m else None


def dock_single(vina_exe, receptor, box_txt, pdbqt_str, out_pose_path, exhaustiveness=8):
    with tempfile.NamedTemporaryFile("w", suffix=".pdbqt", delete=False) as tmp:
        tmp.write(pdbqt_str)
        lig_path = tmp.name

    try:
        res = subprocess.run(
            [
                vina_exe,
                "--receptor", receptor,
                "--ligand", lig_path,
                "--config", box_txt,
                "--exhaustiveness", str(exhaustiveness),
                "--num_modes", "5",
                "--out", out_pose_path,
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            return None, res.stderr.strip() or f"Vina exited {res.returncode}"
        affinity = parse_vina_best_affinity(res.stdout)
        return affinity, None
    finally:
        if os.path.exists(lig_path):
            os.remove(lig_path)


def dock_with_stereoisomers(
    vina_exe,
    receptor,
    box_txt,
    smiles,
    pose_dir,
    base_name,
    exhaustiveness=8,
    enumerate_stereo=True,
):
    variants = enumerate_ph74_isomers(smiles, enumerate_stereo=enumerate_stereo)
    if not variants:
        return None, smiles, "", 0, "Invalid SMILES"

    best_aff = None
    best_smi = variants[0]
    best_pose = ""
    last_err = None

    for v_idx, var_smi in enumerate(variants):
        pdbqt_str, prep_err = prepare_ph74_3d(var_smi, apply_protonation=False)
        if prep_err:
            last_err = prep_err
            continue
        pose_path = os.path.join(pose_dir, f"{base_name}_v{v_idx + 1}.pdbqt")
        aff, dock_err = dock_single(vina_exe, receptor, box_txt, pdbqt_str, pose_path, exhaustiveness)
        if dock_err or aff is None:
            last_err = dock_err or "No affinity parsed"
            continue
        if best_aff is None or aff < best_aff:
            best_aff = aff
            best_smi = var_smi
            best_pose = pose_path

    if best_aff is None:
        return None, variants[0], "", len(variants), last_err or "Docking failed"
    return best_aff, best_smi, best_pose, len(variants), "OK"


def main():
    parser = argparse.ArgumentParser(description="Batch AutoDock Vina docking for REINVENT4 Top molecules")
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--top_n", type=int, default=10)
    parser.add_argument("--exhaustiveness", type=int, default=8)
    parser.add_argument("--receptor", default=DEFAULT_RECEPTOR)
    parser.add_argument("--box", default=DEFAULT_BOX)
    parser.add_argument("--vina", default=DEFAULT_VINA)
    parser.add_argument("--out_csv", default=DEFAULT_OUT_CSV)
    parser.add_argument("--pose_dir", default=DEFAULT_POSE_DIR)
    args = parser.parse_args()

    os.makedirs(args.pose_dir, exist_ok=True)
    df = pd.read_csv(args.csv)
    valid = df[df["SMILES_state"] == 1].copy()

    # 规范化 SMILES 去重并按 MPO Score 降序取 Top N
    valid["canon_smiles"] = valid["SMILES"].apply(lambda s: Chem.CanonSmiles(s) if Chem.MolFromSmiles(s) else None)
    valid = valid.dropna(subset=["canon_smiles"]).sort_values("Score", ascending=False)
    top_df = valid.drop_duplicates(subset=["canon_smiles"]).head(args.top_n).copy().reset_index(drop=True)

    # 加入原始种子 (S)-Ibuprofen 作为参照基线
    ref_row = pd.DataFrame([{
        "canon_smiles": Chem.CanonSmiles("CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"),
        "SMILES": "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1",
        "Score": None,
        "LogD-Guard (raw)": 0.5098,
        "SA_Score (raw)": 2.1918,
        "QED (raw)": 0.8216,
        "step": 0,
        "Role": "Seed_Ibuprofen_Ref",
    }])
    top_df["Role"] = [f"REINVENT_Top{i+1}" for i in range(len(top_df))]
    run_df = pd.concat([ref_row, top_df], ignore_index=True)

    affinities = []
    pose_files = []
    statuses = []
    t_start = time.time()

    for idx, row in run_df.iterrows():
        role = row["Role"]
        smi = row["canon_smiles"]
        t0 = time.time()
        pdbqt_str, prep_err = prepare_ph74_3d(smi)
        if prep_err:
            affinities.append(None)
            pose_files.append("")
            statuses.append(prep_err)
            print(f"[{idx+1}/{len(run_df)}] {role} | FAILED prep: {prep_err}")
            continue

        pose_path = os.path.join(args.pose_dir, f"{role}.pdbqt")
        aff, dock_err = dock_single(args.vina, args.receptor, args.box, pdbqt_str, pose_path, args.exhaustiveness)
        dt = time.time() - t0
        if dock_err or aff is None:
            affinities.append(None)
            pose_files.append("")
            statuses.append(dock_err or "No affinity parsed")
            print(f"[{idx+1}/{len(run_df)}] {role} | FAILED dock: {dock_err}")
        else:
            affinities.append(aff)
            pose_files.append(pose_path)
            statuses.append("OK")
            logd_val = row.get("LogD-Guard (raw)", None)
            print(f"[{idx+1}/{len(run_df)}] {role:20s} | Vina={aff:6.3f} kcal/mol | LogD={logd_val:.2f} | {dt:.1f}s | {smi}")

    run_df["Vina_Affinity_kcal_mol"] = affinities
    run_df["Pose_File"] = pose_files
    run_df["Dock_Status"] = statuses

    cols = [
        "Role",
        "canon_smiles",
        "Vina_Affinity_kcal_mol",
        "Score",
        "LogD-Guard (raw)",
        "SA_Score (raw)",
        "QED (raw)",
        "step",
        "Dock_Status",
        "Pose_File",
    ]
    out_df = run_df[cols].sort_values("Vina_Affinity_kcal_mol", ascending=True, na_position="last")
    out_df.to_csv(args.out_csv, index=False)
    print(f"\nDone in {time.time() - t_start:.1f}s. Saved: {args.out_csv}")


if __name__ == "__main__":
    main()
