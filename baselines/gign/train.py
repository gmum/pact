import argparse

import numpy as np
import torch
from torch_geometric.loader import DataLoader

import paths
from baselines.gign import data, model as models


@torch.no_grad()
def rmse(name, model, loader, device):
    model.eval()
    errors = torch.cat([(models.call(name, model, b.to(device)) - b.y).square() for b in loader])
    model.train()
    return float(errors.mean().sqrt())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=models.MODELS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    net = models.build(args.model).to(device)
    train = DataLoader(data.load("train"), batch_size=128, shuffle=True, num_workers=4)
    val = DataLoader(data.load("val"), batch_size=128)
    optimizer = torch.optim.Adam(net.parameters(), lr=5e-4, weight_decay=1e-6)
    checkpoint = paths.WORK / "gign" / f"{args.model}_seed{args.seed}.pt"
    best, stale = float("inf"), 0
    for epoch in range(800):
        for batch in train:
            batch = batch.to(device)
            loss = torch.nn.functional.mse_loss(models.call(args.model, net, batch), batch.y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        score = rmse(args.model, net, val, device)
        if score < best:
            best, stale = score, 0
            torch.save(net.state_dict(), checkpoint)
        elif (stale := stale + 1) > 100:
            break
        print(f"epoch {epoch}: validation RMSE {score:.4f} (best {best:.4f})", flush=True)
    print("saved", checkpoint)
