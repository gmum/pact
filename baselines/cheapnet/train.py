import argparse
import os

os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

import paths
from baselines.cheapnet import data, model as models
from train import seed_everything

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_everything(args.seed)
    net = models.build().to(device)
    train = DataLoader([Data(**{f: g[f] for f in models.FIELDS}) for g in data.load("train")], batch_size=128,
                       shuffle=True, num_workers=4)
    val = data.load("val")
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", factor=0.5, patience=50)
    checkpoint = paths.WORK / "cheapnet" / f"CheapNet_seed{args.seed}.pt"
    best, stale = float("inf"), 0
    for epoch in range(800):
        net.train()
        for batch in train:
            batch = batch.to(device)
            loss = torch.nn.functional.mse_loss(net(batch), batch.y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        net.eval()
        score = float(np.sqrt(np.mean((models.predict(net, val, device) - np.array([float(g.y) for g in val])) ** 2)))
        scheduler.step(score)
        if score < best:
            best, stale = score, 0
            torch.save(net.state_dict(), checkpoint)
        elif (stale := stale + 1) > 100:
            break
        print(f"epoch {epoch}: validation RMSE {score:.4f} (best {best:.4f})", flush=True)
    print("saved", checkpoint)
