import argparse
import json
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import molgrid
import numpy as np
import pandas as pd
import torch

import paths
from baselines import ledgers
from baselines.censible.data import ROOT, terms

sys.path.insert(0, str(paths.UPSTREAM / "CENsible"))
from censible.CEN_model import CENet

PARTS = ("test", "removals", "moves")
MODEL = {}


def load(run):
    """A training run's model, kept terms and their scales, as upstream's load_model reads them."""
    torch.set_num_threads(1)
    scales = torch.tensor(np.load(f"{run}/precalc_term_scales.npy"))
    model = CENet((28, 48, 48, 48), len(scales))
    model.load_state_dict(torch.load(f"{run}/model.pt", map_location="cpu", weights_only=True))
    MODEL.update(net=model.eval(), keep=torch.tensor(np.load(f"{run}/which_precalc_terms_to_keep.npy")), scales=scales)


@torch.no_grad()
def score(receptor, ligand):
    with tempfile.NamedTemporaryFile("w", suffix=".types") as types:
        types.write(f"{terms(receptor, ligand)} {receptor} {ligand}\n")
        types.flush()
        provider = molgrid.ExampleProvider(default_batch_size=1)
        provider.populate(types.name)
    batch, labels, grid = provider.next_batch(), torch.zeros(1, provider.num_labels()), torch.zeros(1, 28, 48, 48, 48)
    batch.extract_labels(labels)
    molgrid.GridMaker().forward(batch, grid)
    return float(MODEL["net"](grid, labels[:, MODEL["keep"]] * MODEL["scales"])[0])


def without(text, keys):
    """PDB text without the residues whose (chain, number, insertion code) are in `keys`. CONECT records only lose
    the deleted atoms, since Open Babel ignores a record that names a missing atom."""
    def deleted(line):
        return line.startswith(("ATOM", "HETATM")) and (line[21], int(line[22:26]), line[26]) in keys

    lines = text.splitlines(keepends=True)
    gone = {line[6:11].strip() for line in lines if deleted(line)}
    out = []
    for line in lines:
        if line.startswith("CONECT"):
            body = line.rstrip("\n")[6:]
            serials = [body[i:i + 5] for i in range(0, len(body), 5)]
            kept = [s for s in serials[1:] if s.strip() and s.strip() not in gone]
            if serials and serials[0].strip() not in gone and kept:
                out.append("CONECT" + serials[0] + "".join(kept) + "\n")
        elif not deleted(line):
            out.append(line)
    return "".join(out)


def predict(job):
    """(complex, PDB keys of the residues to delete, ligand file name) -> prediction."""
    pdb_id, keys, ligand = job
    receptor, ligand = ROOT / pdb_id / "receptor.pdb", ROOT / pdb_id / ligand
    if not keys:
        return score(receptor, ligand)
    with tempfile.NamedTemporaryFile("w", suffix=".pdb") as carved:
        carved.write(without(receptor.read_text(), {tuple(k) for k in keys}))
        carved.flush()
        return score(carved.name, ligand)


def test_set(pool, test):
    names = [Path(line[-1]).parent.name for line in test]
    y_hat = pool.map(predict, [(p, [], "ligand.mol2") for p in names], chunksize=1)
    return pd.DataFrame({"pdb_id": names, "y": [float(line[0]) for line in test], "y_hat": y_hat}).assign(set="lp_test")


def removals(pool, plan):
    """Residue scores, removals (claimed: summed scores; observed: the fall in the prediction) and the predictions
    before any removal."""
    def predictions(sets):
        keys = [[k for r in residues for k in plan[p]["residues"][str(r)]] for p, residues in sets]
        return pool.map(predict, [(p, k, "ligand.mol2") for (p, _), k in zip(sets, keys)], chunksize=1)

    base = dict(zip(plan, predictions([(p, []) for p in plan])))
    singles = [(p, [int(r)]) for p in plan for r in plan[p]["residues"]]
    scores = {p: {} for p in plan}
    for (p, (r,)), y_hat in zip(singles, predictions(singles)):
        scores[p][r] = base[p] - y_hat
    sets, rows = [], []
    for p in plan:
        top = sorted(scores[p], key=lambda r: -abs(scores[p][r]))
        rows.append((p, "top", 1, scores[p][top[0]], scores[p][top[0]]))
        sets += [(p, "top", top[:5]), (p, "nearest", plan[p]["nearest"])]
        sets += [(p, "random", s) for s in plan[p]["random"]]
    joint = predictions([(p, residues) for p, _, residues in sets])
    rows += [(p, rule, 5, sum(scores[p].get(r, 0.0) for r in residues), base[p] - y_hat)
             for (p, rule, residues), y_hat in zip(sets, joint)]
    return (pd.DataFrame([(p, r, s) for p in plan for r, s in scores[p].items()],
                         columns=["pdb_id", "residue", "score"]),
            pd.DataFrame(rows, columns=["pdb_id", "rule", "k", "claimed", "observed"]),
            pd.DataFrame({"pdb_id": list(base), "y_hat": list(base.values())}))


def moves(pool, plan):
    """The prediction as deposited (rms 0) and after each of four 0.10 A rigid moves of the ligand."""
    rows = [(p, 0.0, 0, "ligand.mol2") for p in plan]
    rows += [(p, 0.10, d, f"ligand.m{d}.mol2") for p in plan for d in range(4)]
    frame = pd.DataFrame(rows, columns=["pdb_id", "rms", "draw", "ligand"])
    frame["y_hat"] = pool.map(predict, [(p, [], ligand) for p, ligand in zip(frame.pdb_id, frame.ligand)], chunksize=1)
    return frame.drop(columns="ligand").assign(residue=None, score=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", required=True,
                        help="a training run's folder: model.pt, the term mask and scales")
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--out", help="default: $PACT_WORK/ledgers/seed<seed>")
    args = parser.parse_args()
    out = Path(args.out or paths.WORK / "ledgers" / f"seed{args.seed}")
    plan = json.loads((ROOT / "plan.json").read_text())
    test = [line.split() for line in open(ROOT / "lppdbbindtest0_cen.types")]
    with Pool(args.workers, load, (args.checkpoint,)) as pool:
        predictions = [test_set(pool, test)] if "test" in args.parts else []
        if "removals" in args.parts:
            residues, removed, base = removals(pool, plan)
            y = {Path(line[-1]).parent.name: float(line[0]) for line in test}
            predictions.append(base.assign(y=base.pdb_id.map(y), set="removal_baseline"))
            for kind, frame in (("residues", residues), ("removals", removed)):
                ledgers.write(frame.assign(seed=args.seed), "censible", kind, out)
        if predictions:
            ledgers.write(pd.concat(predictions).assign(seed=args.seed), "censible", "predictions", out)
        if "moves" in args.parts:
            ledgers.write(moves(pool, plan).assign(seed=args.seed), "censible", "moves", out)
