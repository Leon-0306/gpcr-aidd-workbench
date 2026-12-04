import os
import time

import numpy as np
import pandas as pd
from chemprop import data, featurizers, models, nn
from lightning import pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from rdkit import Chem

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IN_PATH = os.path.join(BASE_DIR, "outputs", "day1_processed_molecules.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
CKPT_NAME = "logd_chemprop_prod"
CKPT_PATH = os.path.join(MODELS_DIR, f"{CKPT_NAME}.ckpt")


def main():
    pl.seed_everything(42)
    t0 = time.time()
    df = pd.read_csv(IN_PATH)

    valid_rows = []
    for _, row in df.iterrows():
        smi = str(row["SMILES"]).strip()
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            valid_rows.append((smi, float(row["Exp_LogD"])))

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(valid_rows))
    val_n = max(1, int(0.05 * len(valid_rows)))
    val_idx = perm[:val_n]
    tr_idx = perm[val_n:]
    print(f"Production Chemprop training: Train={len(tr_idx)}, Val={len(val_idx)}")

    all_data = [data.MoleculeDatapoint.from_smi(smi, [y]) for smi, y in valid_rows]
    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()

    train_dset = data.MoleculeDataset([all_data[i] for i in tr_idx], featurizer)
    val_dset = data.MoleculeDataset([all_data[i] for i in val_idx], featurizer)
    scaler = train_dset.normalize_targets()
    val_dset.normalize_targets(scaler)

    train_loader = data.build_dataloader(train_dset, batch_size=64, shuffle=True, num_workers=0)
    val_loader = data.build_dataloader(val_dset, batch_size=64, shuffle=False, num_workers=0)

    mp = nn.BondMessagePassing(d_h=300, depth=3, dropout=0.1)
    agg = nn.MeanAggregation()
    output_transform = nn.UnscaleTransform.from_standard_scaler(scaler)
    ffn = nn.RegressionFFN(input_dim=300, hidden_dim=300, n_layers=2, dropout=0.1, output_transform=output_transform)
    mpnn = models.MPNN(mp, agg, ffn, batch_norm=True)

    os.makedirs(MODELS_DIR, exist_ok=True)
    if os.path.exists(CKPT_PATH):
        os.remove(CKPT_PATH)

    ckpt_cb = ModelCheckpoint(dirpath=MODELS_DIR, filename=CKPT_NAME, monitor="val_loss", mode="min", save_top_k=1)
    trainer = pl.Trainer(
        max_epochs=30,
        accelerator="cpu",
        devices=1,
        callbacks=[ckpt_cb],
        logger=False,
        enable_progress_bar=False,
    )
    trainer.fit(mpnn, train_loader, val_loader)
    print(f"Saved production Chemprop checkpoint to {ckpt_cb.best_model_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
