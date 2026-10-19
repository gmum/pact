import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import paths
from baselines import common, ledgers
from baselines.cheapnet import data, model as models

PARTS = ("test", "removals", "cohort", "contacts")


def groups(graph):
    """{residue id: its pocket nodes}, in order of first appearance."""
    out = {}
    for node, residue in enumerate(graph.residue_id.tolist()):
        if residue >= 0:
            out.setdefault(residue, []).append(node)
    return out


def without(graph, nodes):
    keep = torch.ones(graph.num_nodes, dtype=torch.bool)
    keep[torch.as_tensor(sorted(nodes), dtype=torch.long)] = False
    out = graph.clone()
    out.edge_index_inter = graph.edge_index_inter[:, keep[graph.edge_index_inter].all(0)]
    return out


def occlusion(model, graphs, device):
    """{name: prediction} and {name: {residue: occlusion effect}}."""
    jobs = [(g, None, None) for g in graphs] + [(g, r, nodes) for g in graphs for r, nodes in groups(g).items()]
    values = models.predict(model, [g if r is None else without(g, nodes) for g, r, nodes in jobs], device)
    base = {g.pdb_id: float(v) for (g, r, _), v in zip(jobs, values) if r is None}
    single = {g.pdb_id: {} for g in graphs}
    for (g, r, _), v in zip(jobs, values):
        if r is not None:
            single[g.pdb_id][r] = base[g.pdb_id] - float(v)
    return base, single


def removals(model, graphs, base, single, device):
    """Remove the top-k residues by |effect|, k random, the k nearest and the top k by attention, together. The
    unused draws keep the paper's random stream."""
    rng, rows = np.random.default_rng(0), []
    for graph in graphs:
        claim, members = single[graph.pdb_id], groups(graph)
        if len(claim) < 2:
            continue
        order = sorted(claim, key=lambda r: -abs(claim[r]))
        ligand = graph.pos[graph.split == 0]
        distance = {r: float((graph.pos[nodes][:, None] - ligand[None]).norm(dim=-1).min())
                    for r, nodes in members.items()}
        near, every = sorted(distance, key=distance.get), list(claim)
        jobs = []
        for k in common.K_VALUES:
            if k <= len(order):
                jobs += [("top", k, order[:k]), ("random", k, list(rng.choice(every, size=k, replace=False))),
                         ("nearest", k, near[:k])]
        for fraction in (0.10, 0.25, 0.50):
            rng.choice(every, size=max(1, int(round(fraction * len(every)))), replace=False)
        for fraction in (0.05, 0.10, 0.20, 0.30, 0.50):
            n = min(len(order) - 1, max(1, int(round(fraction * len(order)))))
            for _ in range(2 * 5):
                rng.choice(every, size=n, replace=False)
        mass = models.attention(model, graph)
        attention = {r: float(mass[nodes].sum()) for r, nodes in members.items()}
        ranked = sorted(attention, key=lambda r: -attention[r])
        jobs += [("attention", k, ranked[:k]) for k in common.K_VALUES if k <= len(ranked)]
        removed = [without(graph, [i for r in residues for i in members[r]]) for *_, residues in jobs]
        after = models.predict(model, removed, device)
        rows += [{"pdb_id": graph.pdb_id, "rule": rule, "k": k, "claimed": sum(claim[r] for r in residues),
                  "observed": base[graph.pdb_id] - a} for (rule, k, residues), a in zip(jobs, after)]
    return pd.DataFrame(rows)


def moves(model, sample, device):
    """Predictions and occlusion scores as deposited (rms 0) and after each of four 0.10 A rigid moves."""
    base, single = occlusion(model, sample, device)
    rows = [{"pdb_id": p, "rms": 0.0, "draw": 0, "residue": r, "score": s, "y_hat": base[p]}
            for p in base for r, s in single[p].items()]
    shifted = [data.build((f"{g.pdb_id}_m{draw}", g.pdb_id, float(g.y))) for g in sample for draw in range(4)]
    base, single = occlusion(model, [g for g in shifted if not isinstance(g, tuple)], device)
    rows += [{"pdb_id": tag.split("_m")[0], "rms": 0.10, "draw": int(tag.split("_m")[1]), "residue": r, "score": s,
              "y_hat": base[tag]} for tag in base for r, s in single[tag].items()]
    return pd.DataFrame(rows)


def contacts(model, graphs, device):
    """The occlusion effect of each ligand-atom--residue contact."""
    rows = []
    for graph in graphs:
        source, target = graph.edge_index_inter
        n = int((graph.split == 0).sum())
        atom = torch.where(source < n, source, target)
        residue = graph.residue_id[torch.where(source < n, target, source)]
        units = sorted({(int(a), int(r)) for a, r in zip(atom, residue)})
        variants = [graph] + [graph.clone() for _ in units]
        for variant, (a, r) in zip(variants[1:], units):
            variant.edge_index_inter = graph.edge_index_inter[:, ~((atom == a) & (residue == r))]
        values = models.predict(model, variants, device)
        rows += [{"pdb_id": graph.pdb_id, "ligand_atom": a, "residue": r, "score": float(values[0] - v)}
                 for (a, r), v in zip(units, values[1:])]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    parser.add_argument("--out", help="default: $PACT_WORK/ledgers/seed<seed>")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, out = models.load(args.checkpoint, device), Path(args.out or paths.WORK / "ledgers" / f"seed{args.seed}")
    test = data.load("test")
    by_id = {g.pdb_id: g for g in test}
    if {"test", "removals"} & set(args.parts):
        base, single = occlusion(net, test, device)
    if "test" in args.parts:
        predictions = pd.DataFrame({"set": "lp_test", "pdb_id": list(base), "y": [float(by_id[p].y) for p in base],
                                    "y_hat": list(base.values())})
        ledgers.write(predictions.assign(seed=args.seed), "cheapnet", "predictions", out)
        shared = common.residue_names()
        residues = pd.DataFrame([(p, r, s) for p, d in single.items() for r, s in d.items()
                                 if str(r) in shared.get(p, {})], columns=["pdb_id", "residue", "score"])
        ledgers.write(residues.assign(seed=args.seed), "cheapnet", "residues", out)
    if "removals" in args.parts:
        ledgers.write(removals(net, test, base, single, device).assign(seed=args.seed), "cheapnet", "removals", out)
    if "cohort" in args.parts:
        sample = [by_id[p] for p in common.cohort(first_draw=True) if p in by_id]
        ledgers.write(moves(net, sample, device).assign(seed=args.seed), "cheapnet", "moves", out)
    if "contacts" in args.parts:
        sample = [by_id[p] for p in paths.need("cohorts/sparsity_1860.txt").read_text().split() if p in by_id]
        ledgers.write(contacts(net, sample, device).assign(seed=args.seed), "cheapnet", "contacts", out)
