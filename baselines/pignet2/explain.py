import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch

import paths
from baselines import common, ledgers, rigid
from baselines.pignet2 import data, model as models

PARTS = ("test", "channels", "contacts", "moves")


@torch.no_grad()
def explain(model, complex_):
    """Each pair's ligand atom, residue id, distance, pK per channel (divided by the rotor penalty, so the pairs sum
    to the prediction) and undivided pK; and the prediction in pK."""
    sample = Batch.from_data_list([complex_])
    index, distance, energy, penalty = models.pairs(model, sample)
    total = float(model(sample)[0].sum())
    if abs(float((energy / penalty).sum()) - total) > 1e-3:
        raise RuntimeError(f"{complex_.key}: the pairs do not add up to the prediction")
    n = int(complex_.is_ligand.sum())
    residue = np.array(common.residue_of(complex_.key, complex_.pos[n:], tolerance=0.01))
    frame = pd.DataFrame({"ligand_atom": index[0].numpy(), "residue": residue[index[1].numpy() - n],
                          "distance": distance.numpy()})
    for i, channel in enumerate(models.CHANNELS):
        frame[channel] = -(energy[i] / penalty).numpy() / models.KCAL_PER_PK
    frame["undivided"] = -energy.sum(0).numpy() / models.KCAL_PER_PK
    return frame, -total / models.KCAL_PER_PK


def residues(model, complex_):
    """Each shared residue's score (its pairs' divided pK) and the prediction."""
    pairs, y_hat = explain(model, complex_)
    pairs = pairs[pairs.residue.isin({int(r) for r in common.residue_names()[complex_.key]})]
    return pairs[list(models.CHANNELS)].sum(axis=1).groupby(pairs.residue).sum(), y_hat


def test_set(model, complexes):
    predictions, scores = [], []
    for complex_ in complexes:
        score, y_hat = residues(model, complex_)
        predictions.append((complex_.key, float(complex_.y), y_hat))
        scores.append(score.rename("score").reset_index().assign(pdb_id=complex_.key))
    return pd.DataFrame(predictions, columns=["pdb_id", "y", "y_hat"]).assign(set="lp_test"), pd.concat(scores)


def channels(model, complexes):
    rows = []
    for complex_ in complexes:
        pairs, _ = explain(model, complex_)
        shared = {int(r) for r in common.residue_names()[complex_.key]}
        kept = pairs[pairs.residue.isin(shared)]
        pairs = kept.groupby(["ligand_atom", "residue"], as_index=False)[list(models.CHANNELS)].sum()
        rows.append(pairs.melt(["ligand_atom", "residue"], var_name="channel", value_name="score")
                    .assign(pdb_id=complex_.key))
    return pd.concat(rows)


def contacts(model, complexes):
    rows = []
    for complex_ in complexes:
        pairs, _ = explain(model, complex_)
        pairs = pairs[pairs.distance <= common.CONTACT].rename(columns={"undivided": "score"})
        rows.append(pairs.groupby(["ligand_atom", "residue"], as_index=False).score.sum().assign(pdb_id=complex_.key))
    return pd.concat(rows)


def moves(model, complexes):
    """Residue scores and predictions as deposited (rms 0) and after each of four 0.10 A rigid moves."""
    rows = []
    for complex_ in complexes:
        generator = rigid.rotation_stream(complex_.key, 0.10)
        poses = [complex_.pos] + [rigid.rotate_and_translate(complex_.pos.double(), complex_.is_ligand.bool(), 0.10,
                                                             generator).float() for _ in range(4)]
        for draw, pos in enumerate(poses):
            moved = complex_.clone()
            moved.pos = pos
            score, y_hat = residues(model, moved)
            rows += [{"pdb_id": complex_.key, "rms": 0.0 if draw == 0 else 0.10, "draw": max(draw - 1, 0),
                      "residue": r, "score": s, "y_hat": y_hat} for r, s in score.items()]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    parser.add_argument("--out", help="default: $PACT_WORK/ledgers/seed<seed>")
    args = parser.parse_args()
    net, out = models.load(args.checkpoint), Path(args.out or paths.WORK / "ledgers" / f"seed{args.seed}")
    test = {g.key: g for g in data.load("test")}
    if "test" in args.parts:
        predictions, scores = test_set(net, test.values())
        ledgers.write(predictions.assign(seed=args.seed), "pignet2", "predictions", out)
        ledgers.write(scores.assign(seed=args.seed), "pignet2", "residues", out)
    for part, cohort in (("channels", "ids_600_pignet"), ("contacts", "sparsity_1860"),
                         ("moves", "ids_600_pignet_moves")):
        if part in args.parts:
            sample = [test[p] for p in paths.need(f"cohorts/{cohort}.txt").read_text().split() if p in test]
            ledgers.write({"channels": channels, "contacts": contacts, "moves": moves}[part](net, sample)
                          .assign(seed=args.seed), "pignet2", part, out)
