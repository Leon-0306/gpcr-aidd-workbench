import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from chemprop import data, featurizers, models, nn
from lightning import pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IN_PATH = os.path.join(BASE_DIR, "outputs", "day1_processed_molecules.csv")
CKPT_DIR = os.path.join(BASE_DIR, "outputs", "_chemprop_tmp")


def main():
    pl.seed_everything(42)
    t0 = time.time()
    df = pd.read_csv(IN_PATH)

    scaffolds, valid_rows = [], []
    for idx, row in df.iterrows():
        mol = Chem.MolFromSmiles(str(row["SMILES"]))
        if mol is None:
            continue
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        scaffolds.append(scaf)
        valid_rows.append((str(row["SMILES"]), float(row["Exp_LogD"])))

    # Exact same 80/20 Scaffold Split as V2 / V3 benchmarks
    scaf_to_indices = defaultdict(list)
    for i, s in enumerate(scaffolds):
        scaf_to_indices[s].append(i)
    scaf_sets = sorted(scaf_to_indices.values(), key=lambda x: len(x), reverse=True)
    train_cutoff = int(0.8 * len(valid_rows))
    tr_all_idx, te_idx = [], []
    for s_indices in scaf_sets:
        if len(tr_all_idx) + len(s_indices) <= train_cutoff:
            tr_all_idx.extend(s_indices)
        else:
            te_idx.extend(s_indices)

    # Split 3,360 train into 90% train (3,024) + 10% val (336) for best checkpoint
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(tr_all_idx))
    val_n = int(0.1 * len(tr_all_idx))
    val_idx = [tr_all_idx[i] for i in perm[:val_n]]
    tr_idx = [tr_all_idx[i] for i in perm[val_n:]]

    print(f"Scaffold Split: Train={len(tr_idx)}, Val={len(val_idx)}, Test={len(te_idx)}")

    all_data = [data.MoleculeDatapoint.from_smi(smi, [y]) for smi, y in valid_rows]
    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()

    train_dset = data.MoleculeDataset([all_data[i] for i in tr_idx], featurizer)
    val_dset = data.MoleculeDataset([all_data[i] for i in val_idx], featurizer)
    test_dset = data.MoleculeDataset([all_data[i] for i in te_idx], featurizer)

    scaler = train_dset.normalize_targets()
    val_dset.normalize_targets(scaler)

    train_loader = data.build_dataloader(train_dset, batch_size=64, shuffle=True, num_workers=0)
    val_loader = data.build_dataloader(val_dset, batch_size=64, shuffle=False, num_workers=0)
    test_loader = data.build_dataloader(test_dset, batch_size=64, shuffle=False, num_workers=0)

    mp = nn.BondMessagePassing(d_h=300, depth=3, dropout=0.1)
    agg = nn.MeanAggregation()
    output_transform = nn.UnscaleTransform.from_standard_scaler(scaler)
    ffn = nn.RegressionFFN(input_dim=300, hidden_dim=300, n_layers=2, dropout=0.1, output_transform=output_transform)
    mpnn = models.MPNN(mp, agg, ffn, batch_norm=True)

    os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt_cb = ModelCheckpoint(dirpath=CKPT_DIR, filename="best", monitor="val_loss", mode="min", save_top_k=1)
    trainer = pl.Trainer(
        max_epochs=30,
        accelerator="cpu",
        devices=1,
        callbacks=[ckpt_cb],
        logger=False,
        enable_progress_bar=False,
    )
    trainer.fit(mpnn, train_loader, val_loader)

    best_mpnn = models.MPNN.load_from_checkpoint(ckpt_cb.best_model_path)
    preds_batches = trainer.predict(best_mpnn, test_loader)
    y_pred = torch.cat(preds_batches, dim=0).squeeze(-1).cpu().numpy()
    y_true = np.array([valid_rows[i][1] for i in te_idx])

    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"\n=== Step 3: Chemprop 2.3.1 (D-MPNN, 30 epochs) on 80/20 Scaffold Split ===")
    print(f"MAE={mae:.4f} | RMSE={rmse:.4f} | R2={r2:.4f} | Elapsed={time.time() - t0:.1f}s")

    # Save test predictions for comparison
    pd.DataFrame({
        "SMILES": [valid_rows[i][0] for i in te_idx],
        "Exp_LogD": y_true,
        "Chemprop_Pred": y_pred,
    }).to_csv(os.path.join(BASE_DIR, "outputs", "chemprop_scaffold_test_preds.csv"), index=False)


if __name__ == "__main__":
    main()
