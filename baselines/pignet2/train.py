import argparse
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch_geometric.loader import DataLoader

import paths
from baselines.pignet2 import data, model as models

CONFIG = OmegaConf.create({
    "run": {"batch_size": 64, "max_epochs": 400, "patience": 20, "lr": 4e-4, "weight_decay": 0.0, "dropout_rate": 0.1,
            "loss_dvdw_ratio": 10.0},
    "model": {"n_gnn": 3, "dim_gnn": 128, "dim_mlp": 128, "interconv": True, "vdw_N_short": 6, "vdw_N_long": 6,
              "rotor_penalty": True, "conv_range": [0.5, 5.0], "interaction_range": [0.5, 999.0],
              "dev_vdw_radii_coeff": 0.2, "vdw_epsilon_scale": [0.0178, 0.0356], "hydrogen_bond_cutoffs": [-0.7, 0.0],
              "metal_ligand_cutoffs": [-0.7, 0.0], "hydrophobic_cutoffs": [0.5, 1.5], "include_ionic": False,
              "ionic_cutoffs": [-101.0, -100.0]},
})


def kcal(graphs):
    for graph in graphs:
        graph.y = -graph.y * models.KCAL_PER_PK
    return graphs


@torch.no_grad()
def rmse(model, loader, device):
    model.eval()
    errors = [model(batch.to(device))[0].sum(-1) - batch.y.view(-1) for batch in loader]
    return float(torch.cat(errors).pow(2).mean().sqrt())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", help="default: $PACT_WORK/pignet2_seed<seed>")
    args = parser.parse_args()
    out = Path(args.out or paths.WORK / f"pignet2_seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, val = kcal(data.load("train")), kcal(data.load("val"))
    loader = DataLoader(train, CONFIG.run.batch_size, shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    model = models.build(CONFIG, train[0].x.size(-1)).to(device)
    optimizer = model.configure_optimizers()
    best, stale = math.inf, 0
    for epoch in range(1, CONFIG.run.max_epochs + 1):
        model.train()
        for batch in loader:
            model.zero_grad(set_to_none=True)
            model.training_step({"scoring": batch.to(device)}).backward()
            optimizer.step()
        error = rmse(model, DataLoader(val, CONFIG.run.batch_size), device)
        best, stale = (error, 0) if error < best else (best, stale + 1)
        if stale == 0:
            torch.save({"epoch": epoch, "config": OmegaConf.to_container(CONFIG), "in_features": model.in_features,
                        "model_state_dict": model.state_dict(), "seed": args.seed}, out / "best.pt")
        print(f"epoch {epoch} validation RMSE {error:.4f} (best {best:.4f})", flush=True)
        if stale >= CONFIG.run.patience:
            break
