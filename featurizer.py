import numpy as np
from dimorphite_dl import protonate_smiles
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, MACCSkeys, QED, rdFingerprintGenerator

_MFG = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_ACID_PAT = Chem.MolFromSmarts("[CX3](=O)[OX2H1,O-]")
_TETRAZOLE_PAT = Chem.MolFromSmarts("c1nnnn1")
_SULFONAMIDE_PAT = Chem.MolFromSmarts("[SX4](=O)(=O)[NX3]")
_AMINE_PAT = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(N[a]);!$(NS(=O)=O);!$([N+])]")
_PYRIDINE_PAT = Chem.MolFromSmarts("n1ccccc1")
_PHENOL_PAT = Chem.MolFromSmarts("[OX2H1][c]")

def featurize_mol(mol):
    """提取混合特征：2048维 Morgan 指纹 + 8维理化与电离描述符"""
    fp_np = _MFG.GetFingerprintAsNumPy(mol)
    fp_bv = _MFG.GetFingerprint(mol)

    has_acid = int(mol.HasSubstructMatch(_ACID_PAT) or mol.HasSubstructMatch(_TETRAZOLE_PAT))
    has_amine = int(mol.HasSubstructMatch(_AMINE_PAT))

    desc = np.array([
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.TPSA(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol),
        Descriptors.NumRotatableBonds(mol),
        has_acid,
        has_amine,
    ], dtype=np.float32)

    features = np.concatenate([fp_np.astype(np.float32), desc])
    return features, fp_bv


def featurize_mol_v3(mol):
    """V3 增强特征：2048 Count Morgan + 167 MACCS + 27 维 pH 7.4 电离(Dimorphite-DL)与理化描述符"""
    fp_cnt = _MFG.GetCountFingerprintAsNumPy(mol).astype(np.float32)
    fp_bv = _MFG.GetFingerprint(mol)
    maccs = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)

    smi = Chem.MolToSmiles(mol)
    pos_atoms, neg_atoms, net_charge = 0.0, 0.0, 0.0
    ph74_clogp = Descriptors.MolLogP(mol)
    ph74_tpsa = Descriptors.TPSA(mol)
    try:
        prot_list = protonate_smiles(smi, ph_min=7.4, ph_max=7.4, max_variants=1)
        if prot_list:
            pm = Chem.MolFromSmiles(prot_list[0])
            if pm is not None:
                charges = [a.GetFormalCharge() for a in pm.GetAtoms()]
                pos_atoms = float(sum(1 for c in charges if c > 0))
                neg_atoms = float(sum(1 for c in charges if c < 0))
                net_charge = float(sum(charges))
                ph74_clogp = Descriptors.MolLogP(pm)
                ph74_tpsa = Descriptors.TPSA(pm)
    except Exception:
        pass

    is_zwitterion = float(pos_atoms > 0 and neg_atoms > 0)
    n_acid = float(len(mol.GetSubstructMatches(_ACID_PAT)) + len(mol.GetSubstructMatches(_TETRAZOLE_PAT)))
    n_sulfonamide = float(len(mol.GetSubstructMatches(_SULFONAMIDE_PAT)))
    n_amine = float(len(mol.GetSubstructMatches(_AMINE_PAT)))
    n_pyridine = float(len(mol.GetSubstructMatches(_PYRIDINE_PAT)))
    n_phenol = float(len(mol.GetSubstructMatches(_PHENOL_PAT)))

    desc = np.array([
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        ph74_clogp,
        Descriptors.TPSA(mol),
        ph74_tpsa,
        Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol),
        Descriptors.NumRotatableBonds(mol),
        Descriptors.FractionCSP3(mol),
        Descriptors.RingCount(mol),
        Descriptors.NumAromaticRings(mol),
        Descriptors.NumAliphaticRings(mol),
        Descriptors.NumHeteroatoms(mol),
        Descriptors.HeavyAtomCount(mol),
        Descriptors.MolMR(mol),
        Descriptors.BertzCT(mol),
        Descriptors.LabuteASA(mol),
        QED.qed(mol),
        pos_atoms,
        neg_atoms,
        net_charge,
        is_zwitterion,
        n_acid,
        n_sulfonamide,
        n_amine,
        n_pyridine,
        n_phenol,
    ], dtype=np.float32)

    features = np.nan_to_num(np.concatenate([fp_cnt, maccs, desc]), nan=0.0, posinf=0.0, neginf=0.0)
    return features, fp_bv
