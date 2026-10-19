import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import paths
from baselines import common, ledgers, rigid
from baselines.rfscore import data

PARTS = ("test", "cohort", "external")


def descriptor(table, removed=()):
    return sum((row for r, row in table.items() if r not in removed), np.zeros(36))


def occlusion(forest, complexes):
    """{name: prediction} and {name: {contacted residue: occlusion effect}} for {name: (counts, contacts)}."""
    jobs = [(n, None) for n in complexes] + [(n, r) for n, (_, near) in complexes.items() for r in near]
    values = forest.predict(np.array([descriptor(complexes[n][0], () if r is None else (r,)) for n, r in jobs]))
    base = {n: float(v) for (n, r), v in zip(jobs, values) if r is None}
    single = {n: {} for n in complexes}
    for (n, r), v in zip(jobs, values):
        if r is not None:
            single[n][r] = base[n] - float(v)
    return base, single


def removals(forest, complexes, base, single):
    jobs = [(n, *job) for n, (_, near) in complexes.items() for job in common.removal_jobs(single[n], near)]
    after = forest.predict(np.array([descriptor(complexes[n][0], residues) for n, _, _, residues, _ in jobs]))
    return pd.DataFrame([{"pdb_id": n, "rule": rule, "k": k, "claimed": claimed, "observed": base[n] - a}
                         for (n, rule, k, _, claimed), a in zip(jobs, after)])


def moves(forest, pdb_ids, base, single):
    """Predictions and occlusion scores as deposited (rms 0) and after each 0.10 A translation."""
    rows = [{"pdb_id": p, "rms": 0.0, "draw": 0, "residue": r, "score": s, "y_hat": base[p]}
            for p in base for r, s in single[p].items()]
    directions = rigid.translations(common.cohort())
    shifted = {f"{p} {draw}": data.counts(p, 0.10 * d) for p in pdb_ids for draw, d in enumerate(directions[p])}
    base, single = occlusion(forest, {tag: c for tag, c in shifted.items() if c[1]})
    rows += [{"pdb_id": tag.split()[0], "rms": 0.10, "draw": int(tag.split()[1]), "residue": r, "score": s,
              "y_hat": base[tag]} for tag in base for r, s in single[tag].items()]
    return pd.DataFrame(rows)


def external(forest):
    built = {key: data.build(key) for key in common.external()}
    keys = [k for k, b in built.items() if len(b) == 3]
    return pd.DataFrame({"set": [k.split("__")[0] for k in keys], "pdb_id": [k.split("__")[1] for k in keys],
                         "y": [common.external()[k][1] for k in keys],
                         "y_hat": forest.predict(np.array([descriptor(built[k][1]) for k in keys]))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    parser.add_argument("--out", help="default: $PACT_WORK/ledgers/seed<seed>")
    args = parser.parse_args()
    with open(args.checkpoint, "rb") as f:
        forest = pickle.load(f)
    out = Path(args.out or paths.WORK / "ledgers" / f"seed{args.seed}")
    test = data.load("test")
    complexes = {p: (table, near) for p, (_, table, near) in test.items()}
    predictions = []
    if "test" in args.parts:
        base, single = occlusion(forest, complexes)
        predictions.append(pd.DataFrame({"set": "lp_test", "pdb_id": list(base), "y": [test[p][0] for p in base],
                                         "y_hat": list(base.values())}))
        residues = pd.DataFrame([(p, r, s) for p, d in single.items() for r, s in d.items()],
                                columns=["pdb_id", "residue", "score"])
        ledgers.write(residues.assign(seed=args.seed), "rfscore", "residues", out)
    if "external" in args.parts:
        predictions.append(external(forest))
    if predictions:
        ledgers.write(pd.concat(predictions).assign(seed=args.seed), "rfscore", "predictions", out)
    if "cohort" in args.parts:
        sample = {p: complexes[p] for p in common.cohort() if p in complexes}
        base, single = occlusion(forest, sample)
        ledgers.write(removals(forest, sample, base, single).assign(seed=args.seed), "rfscore", "removals", out)
        ledgers.write(moves(forest, list(sample), base, single).assign(seed=args.seed), "rfscore", "moves", out)
