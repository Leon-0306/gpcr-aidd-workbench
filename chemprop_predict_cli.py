import argparse
import json
import logging
import os
import sys
import warnings

warnings.filterwarnings("ignore")
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
logging.getLogger("lightning").setLevel(logging.ERROR)

import torch
from chemprop import data, featurizers, models
from lightning import pytorch as pl

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CKPT = os.path.join(BASE_DIR, "models", "logd_chemprop_prod.ckpt")


def predict_smiles(smiles_list, ckpt_path):
    if not smiles_list:
        return []
    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
    dpoints = [data.MoleculeDatapoint.from_smi(s) for s in smiles_list]
    dset = data.MoleculeDataset(dpoints, featurizer)
    loader = data.build_dataloader(dset, batch_size=64, shuffle=False, num_workers=0)

    mpnn = models.MPNN.load_from_checkpoint(ckpt_path, map_location="cpu")
    mpnn.eval()
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    preds_batches = trainer.predict(mpnn, loader)
    preds = torch.cat(preds_batches, dim=0).squeeze(-1).cpu().tolist()
    return [float(x) for x in preds]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    args = parser.parse_args()

    payload = json.loads(sys.stdin.read())
    smiles_list = payload.get("smiles", [])
    preds = predict_smiles(smiles_list, args.ckpt)
    sys.stdout.write(json.dumps({"preds": preds}))


if __name__ == "__main__":
    main()
