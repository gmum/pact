import sys

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_dense_adj, to_dense_batch

import paths

sys.path.insert(0, str(paths.UPSTREAM / "CheapNet/cross_dataset"))
from CheapNet import CheapNet, gnn_norm

FIELDS = ("x", "pos", "y", "split", "edge_index_intra", "edge_index_inter")


def build():
    return CheapNet(35, 256, [28, 156])


def load(checkpoint, device="cpu"):
    model = build()
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    return model.to(device).eval()


@torch.no_grad()
def predict(model, graphs, device):
    out = [model(b.to(device)).cpu() for b in DataLoader([Data(**{f: g[f] for f in FIELDS}) for g in graphs], 48)]
    return torch.cat(out).numpy() if out else np.zeros(0)


def pooled(pool, x, data):
    """A DiffPool block's output and its soft cluster assignment (DiffPool.forward returns only the first)."""
    pool.set_edge_index(data, pool.edge)
    dense, mask = to_dense_batch(x, data.batch, fill_value=0, max_num_nodes=pool.max_num)
    adjacency = to_dense_adj(data.edge_index, data.batch, max_num_nodes=pool.max_num)
    s = gnn_norm(pool.gnn_p(dense, adjacency, mask), pool.gnn_p_norm)
    x, adjacency, assignment = pool.pooling(dense, adjacency, s, mask)
    return gnn_norm(pool.out(gnn_norm(pool.gnn_e(x, adjacency), pool.gnn_e_norm)), pool.out_norm), assignment


@torch.no_grad()
def attention(model, graph):
    """Each node's share of the first ligand-to-pocket attention block, spread from pocket clusters to atoms."""
    data = Data(**{f: graph[f] for f in FIELDS}, batch=torch.zeros(graph.num_nodes, dtype=torch.long))
    data = data.to(next(model.parameters()).device)
    x = model.embedding(data.x)
    model.make_edge_index(data)
    for block in (model.GIGNBlock1, model.GIGNBlock2, model.GIGNBlock3):
        x = block(x, data)
    ligand, _ = pooled(model.diffpool1, x, data)
    pocket, assignment = pooled(model.diffpool2, x, data)
    _, weights = model.attblock1(ligand, pocket, pocket)
    mass = (assignment[0] @ weights[0].sum((0, 1))).cpu()
    return torch.cat([mass, torch.zeros(max(graph.num_nodes - len(mass), 0))])[: graph.num_nodes]
