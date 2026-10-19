import argparse

import dgl
import numpy as np
import torch

import paths
from baselines.ign import data, model as models


def batches(complexes, generator=None):
    order = torch.randperm(len(complexes), generator=generator) if generator else torch.arange(len(complexes))
    for start in range(0, len(order), 128):
        chunk = [complexes[i] for i in order[start:start + 128].tolist()]
        yield dgl.batch([c[1] for c in chunk]), dgl.batch([c[2] for c in chunk]), torch.tensor([c[3] for c in chunk])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    net = models.build().to(device)
    train, val = data.load("train"), data.load("val")
    optimizer = torch.optim.Adam(net.parameters(), lr=5e-4, weight_decay=1e-6)
    checkpoint = paths.WORK / "ign" / f"IGN_seed{args.seed}.pt"
    best, stale = float("inf"), 0
    for epoch in range(800):
        net.train()
        for g, g3, y in batches(train, generator):
            loss = torch.nn.functional.mse_loss(net(g.to(device), g3.to(device)).view(-1), y.float().to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        net.eval()
        score = float(np.sqrt(np.mean((models.predict(net, [(c[1], c[2]) for c in val], device)
                                       - np.array([c[3] for c in val])) ** 2)))
        if score < best:
            best, stale = score, 0
            torch.save(net.state_dict(), checkpoint)
        elif (stale := stale + 1) > 100:
            break
        print(f"epoch {epoch}: validation RMSE {score:.4f} (best {best:.4f})", flush=True)
    print("saved", checkpoint)
