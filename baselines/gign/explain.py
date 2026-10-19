import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch, Data

import paths
from baselines import common, ledgers, rigid
from baselines.gign import data, model as models

PARTS = ("test", "cohort", "external")


def without(name, graph, residues):
    """Without the residues' interaction edges (GIGN, EGNN) or atoms (SchNet)."""
    gone = torch.as_tensor(list(residues), dtype=torch.long)
    out = graph.clone()
    if models.EDGE_REMOVAL[name]:
        touched = torch.isin(graph.residue_id[graph.edge_index_inter], gone).any(0)
        out.edge_index_inter = graph.edge_index_inter[:, ~touched]
        return out
    keep = ~torch.isin(graph.residue_id, gone)
    index = torch.full((keep.numel(),), -1, dtype=torch.long)
    index[keep] = torch.arange(int(keep.sum()))
    out = Data(y=graph.y, pdb_id=graph.pdb_id, x=graph.x[keep], z=graph.z[keep], pos=graph.pos[keep],
               residue_id=graph.residue_id[keep], split=graph.split[keep])
    for field in ("edge_index_intra", "edge_index_inter"):
        edges = graph[field]
        out[field] = index[edges[:, keep[edges].all(0)]]
    return out


@torch.no_grad()
def predict(name, model, graphs, device):
    out = []
    for start in range(0, len(graphs), 96):
        batch = Batch.from_data_list(graphs[start:start + 96]).to(device)
        out.append(models.call(name, model, batch).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)


def contacted(graph):
    touched = graph.residue_id[graph.edge_index_inter.reshape(-1)]
    return touched[touched >= 0].unique().tolist()


def occlusion(name, model, graphs, device):
    """Each complex's prediction and each contacted residue's occlusion effect."""
    jobs = [(g, None) for g in graphs] + [(g, r) for g in graphs for r in contacted(g)]
    values = predict(name, model, [g if r is None else without(name, g, [r]) for g, r in jobs], device)
    base = {g.pdb_id: float(v) for (g, r), v in zip(jobs, values) if r is None}
    single = {g.pdb_id: {} for g in graphs}
    for (g, r), v in zip(jobs, values):
        if r is not None:
            single[g.pdb_id][r] = base[g.pdb_id] - float(v)
    return base, single


def nearest(graph):
    ligand, protein = graph.edge_index_inter[:, graph.residue_id[graph.edge_index_inter[1]] >= 0]
    distance = (graph.pos[ligand] - graph.pos[protein]).norm(dim=1)
    return common.nearest(graph.residue_id[protein].tolist(), distance.tolist())


def removals(name, model, graphs, base, single, device):
    jobs = [(g, *job) for g in graphs for job in common.removal_jobs(single[g.pdb_id], nearest(g))]
    after = predict(name, model, [without(name, g, residues) for g, _, _, residues, _ in jobs], device)
    return pd.DataFrame([{"pdb_id": g.pdb_id, "rule": rule, "k": k, "claimed": claimed, "observed": base[g.pdb_id] - a}
                         for (g, rule, k, _, claimed), a in zip(jobs, after)])


def path_gradient(name, model, graph, device, steps=64):
    """Integrated gradients over the interaction edges' weights, from 0 (removed) to 1, summed per residue."""
    batch = Batch.from_data_list([graph]).to(device)
    total = torch.zeros(batch.edge_index_inter.shape[1], device=device)
    for i in range(steps):
        alpha = torch.full_like(total, (i + 1) / steps).requires_grad_()
        models.weighted(name, model, batch, alpha).sum().backward()
        total += alpha.grad
    residue = graph.residue_id[graph.edge_index_inter].max(0).values
    score = (total / steps).cpu()
    return {int(r): float(score[residue == r].sum()) for r in residue.unique()}


def ranked_removals(name, model, graphs, base, scores, device):
    jobs = [(g, *job) for g in graphs for job in common.removal_jobs(scores[g.pdb_id], nearest(g)) if job[0] == "top"]
    after = predict(name, model, [without(name, g, residues) for g, _, _, residues, _ in jobs], device)
    return pd.DataFrame([{"pdb_id": g.pdb_id, "rule": "path_gradient", "k": k, "claimed": claimed,
                          "observed": base[g.pdb_id] - a} for (g, _, k, _, claimed), a in zip(jobs, after)])


def moved(graph, direction):
    """The complex rebuilt with its ligand translated; None if no contact is left."""
    try:
        ligand = common.translated(common.read_ligand(graph.pdb_id), direction)
        return data.make_graph(graph.pdb_id, float(graph.y), ligand)
    except ValueError:
        return None


def moves(name, model, graphs, base, single, device):
    """Predictions and occlusion scores as deposited (rms 0) and after each 0.10 A translation."""
    rows = [{"pdb_id": p, "rms": 0.0, "draw": 0, "residue": r, "score": s, "y_hat": base[p]}
            for p in base for r, s in single[p].items()]
    directions = rigid.translations(common.cohort())
    shifted = []
    for graph in graphs:
        for draw, direction in enumerate(directions[graph.pdb_id]):
            move = moved(graph, 0.10 * direction)
            if move is not None:
                move.pdb_id = f"{graph.pdb_id} {draw}"
                shifted.append(move)
    base, single = occlusion(name, model, shifted, device)
    rows += [{"pdb_id": tag.split()[0], "rms": 0.10, "draw": int(tag.split()[1]), "residue": r, "score": s,
              "y_hat": base[tag]} for tag in base for r, s in single[tag].items()]
    return pd.DataFrame(rows)


def external(name, model, device):
    built = [data.build((key, y)) for key, (_, y, _, _) in common.external().items()]
    graphs = [g for g in built if not isinstance(g, tuple)]
    return pd.DataFrame({"set": [g.pdb_id.split("__")[0] for g in graphs],
                         "pdb_id": [g.pdb_id.split("__")[1] for g in graphs],
                         "y": [float(g.y) for g in graphs], "y_hat": predict(name, model, graphs, device)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=models.MODELS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    parser.add_argument("--out", help="default: $PACT_WORK/ledgers/seed<seed>")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = models.load(args.model, args.checkpoint, device)
    method, out = args.model.lower(), Path(args.out or paths.WORK / "ledgers" / f"seed{args.seed}")
    test = {g.pdb_id: g for g in data.load("test")}
    predictions = []
    if "test" in args.parts:
        base, single = occlusion(args.model, net, list(test.values()), device)
        predictions.append(pd.DataFrame({"set": "lp_test", "pdb_id": list(base), "y": [float(test[p].y) for p in base],
                                         "y_hat": list(base.values())}))
        residues = pd.DataFrame([(p, r, s) for p, d in single.items() for r, s in d.items()],
                                columns=["pdb_id", "residue", "score"])
        ledgers.write(residues.assign(seed=args.seed), method, "residues", out)
    if "external" in args.parts:
        predictions.append(external(args.model, net, device))
    if predictions:
        ledgers.write(pd.concat(predictions).assign(seed=args.seed), method, "predictions", out)
    if "cohort" in args.parts:
        sample = [test[p] for p in common.cohort() if p in test]
        base, single = occlusion(args.model, net, sample, device)
        removed = removals(args.model, net, sample, base, single, device)
        if models.EDGE_REMOVAL[args.model]:
            scores = {g.pdb_id: path_gradient(args.model, net, g, device) for g in sample}
            removed = pd.concat([removed, ranked_removals(args.model, net, sample, base, scores, device)])
        ledgers.write(removed.assign(seed=args.seed), method, "removals", out)
        ledgers.write(moves(args.model, net, sample, base, single, device).assign(seed=args.seed), method, "moves", out)
