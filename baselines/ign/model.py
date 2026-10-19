import sys

import dgl
import dgl.function
import numpy as np
import torch

import paths

for old, new in {"copy_edge": "copy_e", "copy_src": "copy_u", "src_mul_edge": "u_mul_e", "src_mul_dst": "u_mul_v",
                 "src_add_edge": "u_add_e", "copy_dst": "copy_v", "src_div_edge": "u_div_e",
                 "src_sub_edge": "u_sub_e"}.items():
    if not hasattr(dgl.function, old) and hasattr(dgl.function, new):
        setattr(dgl.function, old, getattr(dgl.function, new))
for old, new in {"long": "int64", "bool": "bool_", "object": "object_", "int": "int64", "float": "float64"}.items():
    if old not in vars(np) and new in vars(np):
        setattr(np, old, getattr(np, new))
sys.path.insert(0, str(paths.UPSTREAM / "GIGN/IGN"))
import IGN
from dataset_IGN import mols2graphs


def build():
    return IGN.DTIPredictorV4_V2(node_feat_size=40, edge_feat_size=21, num_layers=3, graph_feat_size=256,
                                 outdim_g3=200, d_FC_layer=200, n_FC_layer=2, dropout=0.1, n_tasks=1)


def load(checkpoint, device="cpu"):
    model = build()
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    return model.to(device).eval()


@torch.no_grad()
def predict(model, pairs, device):
    """Predictions for (covalent graph, interaction graph) pairs."""
    out = []
    for start in range(0, len(pairs), 64):
        chunk = pairs[start:start + 64]
        g, g3 = dgl.batch([p[0] for p in chunk]).to(device), dgl.batch([p[1] for p in chunk]).to(device)
        out.append(model(g, g3).view(-1).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)
