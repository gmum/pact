import importlib.util
import sys

import torch
from rdkit import Chem
from torch_geometric.nn import global_add_pool
from torch_geometric.utils import to_dense_batch

import paths

MODELS = ("GIGN", "EGNN", "SchNet")
EDGE_REMOVAL = {"GIGN": True, "EGNN": True, "SchNet": False}


def upstream(folder, module):
    sys.path.insert(0, str(paths.UPSTREAM / "GIGN" / folder))
    spec = importlib.util.spec_from_file_location(f"{folder}_{module}",
                                                  paths.UPSTREAM / "GIGN" / folder / f"{module}.py")
    loaded = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def radius_graph(pos, r, batch=None, max_num_neighbors=32, loop=False):
    """torch_geometric's radius_graph without torch-cluster, keeping at most the 32 nearest neighbours."""
    if batch is None:
        batch = torch.zeros(pos.size(0), dtype=torch.long, device=pos.device)
    dense, mask = to_dense_batch(pos, batch)
    index, _ = to_dense_batch(torch.arange(pos.size(0), device=pos.device), batch)
    rows, cols = [], []
    with torch.no_grad():
        for start in range(0, dense.size(0), 16):
            piece, submask, subindex = dense[start:start + 16], mask[start:start + 16], index[start:start + 16]
            distance = torch.cdist(piece, piece)
            keep = (distance <= r) & submask[:, :, None] & submask[:, None, :]
            if not loop:
                keep &= ~torch.eye(keep.size(1), dtype=torch.bool, device=pos.device)
            if max_num_neighbors < keep.size(1):
                distance.masked_fill_(~keep, float("inf"))
                limited = torch.zeros_like(keep)
                limited.scatter_(2, distance.topk(max_num_neighbors, dim=2, largest=False).indices, True)
                keep &= limited
            graph, target, source = keep.nonzero(as_tuple=True)
            rows.append(subindex[graph, target])
            cols.append(subindex[graph, source])
    return torch.stack([torch.cat(cols), torch.cat(rows)])


def schnet_types():
    """Atomic number -> upstream SchNet's atom type."""
    symbol2integer = upstream("SchNet", "dataset_SchNet").symbol2integer
    periodic = Chem.GetPeriodicTable()
    table = torch.full((128,), symbol2integer("Unknown"), dtype=torch.long)
    for z in range(1, 119):
        table[z] = symbol2integer(periodic.GetElementSymbol(z))
    return table


def build(name):
    if name == "GIGN":
        return upstream("GIGN", "GIGN").GIGN(35, 256)
    if name == "EGNN":
        return upstream("EGNN", "EGNN").EGNN(35, 256, 1, n_layers=3, normalize=True)
    schnet = upstream("SchNet", "SchNet")
    schnet.radius_graph = radius_graph
    model = schnet.SchNet(num_interactions=3)
    model.types = schnet_types()
    return model


def call(name, model, batch):
    if name == "GIGN":
        return model(batch)
    if name == "EGNN":
        return model(batch.x, batch.pos, torch.cat([batch.edge_index_intra, batch.edge_index_inter], -1), batch.batch)
    return model(model.types.to(batch.z.device)[batch.z], batch.pos, batch.batch)


def load(name, checkpoint, device="cpu"):
    model = build(name)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.to(device).eval()


def weighted(name, model, batch, alpha):
    """GIGN or EGNN with each interaction edge's message (and EGNN's coordinate update) scaled by alpha."""
    if name == "GIGN":
        rbf = sys.modules[type(model.gconv1).__module__]._rbf
        radial = lambda edges: rbf((batch.pos[edges[0]] - batch.pos[edges[1]]).norm(dim=-1), D_min=0.0, D_max=6.0,
                                   D_count=9, device=batch.x.device)
        x = model.lin_node(batch.x)
        for conv in (model.gconv1, model.gconv2, model.gconv3):
            intra = conv.propagate(edge_index=batch.edge_index_intra, x=x, size=None,
                                   radial=conv.mlp_coord_cov(radial(batch.edge_index_intra)))
            inter = conv.propagate(edge_index=batch.edge_index_inter, x=x, size=None,
                                   radial=conv.mlp_coord_ncov(radial(batch.edge_index_inter)) * alpha[:, None])
            x = conv.mlp_node_cov(x + intra) + conv.mlp_node_ncov(x + inter)
        return model.fc(global_add_pool(x, batch.batch)).view(-1)
    edges = torch.cat([batch.edge_index_intra, batch.edge_index_inter], -1)
    weight = torch.cat([torch.ones(batch.edge_index_intra.shape[1], device=alpha.device), alpha])[:, None]
    h, coord = model.embedding_in(batch.x), batch.pos
    row, col = edges
    for i in range(model.n_layers):
        layer = model._modules[f"gcl_{i}"]
        diff = coord[row] - coord[col]
        radial = diff.square().sum(1, keepdim=True)
        if layer.normalize:
            diff = diff / (radial.sqrt() + layer.epsilon)
        feature = layer.edge_model(h[row], h[col], radial, None)
        move = torch.zeros_like(coord).index_add(0, row, diff * layer.coord_mlp(feature) * weight)
        coord = coord + move / torch.zeros_like(coord).index_add(0, row, weight.expand(-1, 3)).clamp(min=1)
        out = layer.node_mlp(torch.cat(
            [h, torch.zeros(h.size(0), feature.size(1), device=h.device).index_add(0, row, feature * weight)], 1))
        h = h + out if layer.residual else out
    return model.fc(global_add_pool(h, batch.batch)).view(-1)
