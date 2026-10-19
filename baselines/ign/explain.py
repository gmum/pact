import argparse
from pathlib import Path

import dgl
import pandas as pd
import torch

import paths
from baselines import common, ledgers, rigid
from baselines.ign import data, model as models

PARTS = ("test", "cohort", "external")


def without(g3, residues):
    residue = g3.ndata["residue_id"]
    source, target = g3.edges()
    gone = torch.as_tensor(list(residues), dtype=torch.long)
    return dgl.remove_edges(g3, (torch.isin(residue[source], gone) | torch.isin(residue[target], gone)).nonzero()[:, 0])


def contacted(g3):
    touched = g3.ndata["residue_id"][torch.cat(g3.edges())]
    return touched[touched >= 0].unique().tolist()


def occlusion(model, complexes, device):
    """{name: prediction} and {name: {contacted residue: occlusion effect}} for (name, g, g3) triples."""
    jobs = [(n, g, g3, None) for n, g, g3 in complexes]
    jobs += [(n, g, g3, r) for n, g, g3 in complexes for r in contacted(g3)]
    values = models.predict(model, [(g, g3 if r is None else without(g3, [r])) for _, g, g3, r in jobs], device)
    base = {n: float(v) for (n, *_, r), v in zip(jobs, values) if r is None}
    single = {n: {} for n, *_ in complexes}
    for (n, *_, r), v in zip(jobs, values):
        if r is not None:
            single[n][r] = base[n] - float(v)
    return base, single


def nearest(g3):
    """Contacted residues by their closest interaction edge (edge feature 0 is 0.1 x the distance)."""
    source, target = g3.edges()
    residue = g3.ndata["residue_id"][target]
    keep = residue >= 0
    return common.nearest(residue[keep].tolist(), g3.edata["e"][keep, 0].tolist())


def removals(model, complexes, base, single, device):
    jobs = [(n, g, g3, *job) for n, g, g3 in complexes for job in common.removal_jobs(single[n], nearest(g3))]
    after = models.predict(model, [(g, without(g3, residues)) for _, g, g3, _, _, residues, _ in jobs], device)
    return pd.DataFrame([{"pdb_id": n, "rule": rule, "k": k, "claimed": claimed, "observed": base[n] - a}
                         for (n, _, _, rule, k, _, claimed), a in zip(jobs, after)])


def path_gradient(model, g, g3, device, steps=64):
    """Integrated gradients over each interaction edge's state at the readout, from 0 to 1, summed per residue."""
    bg, bg3 = dgl.batch([g]).to(device), dgl.batch([g3]).to(device)
    with torch.no_grad():
        state = model.noncov_graph(bg3, model.cov_graph(bg, bg.ndata["h"], bg.edata["e"]), bg3.edata["e"])
    total = torch.zeros(g3.num_edges(), device=device)
    for i in range(steps):
        alpha = torch.full_like(total, (i + 1) / steps).requires_grad_()
        model.FC(model.readout(bg3, state * alpha[:, None])).sum().backward()
        total += alpha.grad
    residue = g3.ndata["residue_id"][torch.stack(g3.edges())].max(0).values
    score = (total / steps).cpu()
    return {int(r): float(score[residue == r].sum()) for r in residue.unique()}


def ranked_removals(model, complexes, base, scores, device):
    jobs = [(n, g, g3, *job) for n, g, g3 in complexes for job in common.removal_jobs(scores[n], nearest(g3))
            if job[0] == "top"]
    after = models.predict(model, [(g, without(g3, residues)) for _, g, g3, _, _, residues, _ in jobs], device)
    return pd.DataFrame([{"pdb_id": n, "rule": "path_gradient", "k": k, "claimed": claimed, "observed": base[n] - a}
                         for (n, _, _, _, k, _, claimed), a in zip(jobs, after)])


def moves(model, complexes, y, base, single, device):
    """Predictions and occlusion scores as deposited (rms 0) and after each 0.10 A translation."""
    rows = [{"pdb_id": p, "rms": 0.0, "draw": 0, "residue": r, "score": s, "y_hat": base[p]}
            for p in base for r, s in single[p].items()]
    shifted = []
    for name, *_ in complexes:
        for tag in (f"{name} {draw}" for draw in range(3)):
            if (data.MOLS / f"{tag}.pkl").exists():
                try:
                    g, g3 = data.make_graph(tag, y[name])
                except Exception:
                    continue
                if g3.num_edges():
                    shifted.append((tag, g, g3))
    base, single = occlusion(model, shifted, device)
    rows += [{"pdb_id": tag.split()[0], "rms": 0.10, "draw": int(tag.split()[1]), "residue": r, "score": s,
              "y_hat": base[tag]} for tag in base for r, s in single[tag].items()]
    return pd.DataFrame(rows)


def external(model, device):
    built = [data.build((k, common.external()[k][1])) for k in common.external() if (data.MOLS / f"{k}.pkl").exists()]
    built = [b for b in built if len(b) == 4]
    keys, pairs = [b[0] for b in built], [b[1:3] for b in built]
    return pd.DataFrame({"set": [k.split("__")[0] for k in keys], "pdb_id": [k.split("__")[1] for k in keys],
                         "y": [common.external()[k][1] for k in keys], "y_hat": models.predict(model, pairs, device)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    parser.add_argument("--out", help="default: $PACT_WORK/ledgers/seed<seed>")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, out = models.load(args.checkpoint, device), Path(args.out or paths.WORK / "ledgers" / f"seed{args.seed}")
    loaded = data.load("test")
    test, y = {n: (n, g, g3) for n, g, g3, _ in loaded}, {n: label for n, _, _, label in loaded}
    predictions = []
    if "test" in args.parts:
        base, single = occlusion(net, list(test.values()), device)
        predictions.append(pd.DataFrame({"set": "lp_test", "pdb_id": list(base), "y": [y[p] for p in base],
                                         "y_hat": list(base.values())}))
        residues = pd.DataFrame([(p, r, s) for p, d in single.items() for r, s in d.items()],
                                columns=["pdb_id", "residue", "score"])
        ledgers.write(residues.assign(seed=args.seed), "ign", "residues", out)
    if "external" in args.parts:
        predictions.append(external(net, device))
    if predictions:
        ledgers.write(pd.concat(predictions).assign(seed=args.seed), "ign", "predictions", out)
    if "cohort" in args.parts:
        sample = [test[p] for p in common.cohort() if p in test]
        base, single = occlusion(net, sample, device)
        scores = {n: path_gradient(net, g, g3, device) for n, g, g3 in sample}
        removed = pd.concat([removals(net, sample, base, single, device),
                             ranked_removals(net, sample, base, scores, device)])
        ledgers.write(removed.assign(seed=args.seed), "ign", "removals", out)
        ledgers.write(moves(net, sample, y, base, single, device).assign(seed=args.seed), "ign", "moves", out)
