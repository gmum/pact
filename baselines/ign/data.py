import argparse
import pickle
import tempfile
from multiprocessing import Pool

import torch

import paths
from baselines import common
from baselines.ign.model import mols2graphs
from baselines.ign.mols import MOLS

CACHE = paths.WORK / "ign"


def make_graph(name, y):
    """(covalent graph, interaction graph) of one exported complex, each node with its residue id (-1: ligand)."""
    with open(MOLS / f"{name}.pkl", "rb") as f:
        ligand, pocket, residue = pickle.load(f)
    with tempfile.TemporaryDirectory() as folder:
        with open(f"{folder}/mols", "wb") as f:
            pickle.dump((ligand, pocket), f, protocol=4)
        mols2graphs(f"{folder}/mols", float(y), f"{folder}/graph", 5.0)
        g, g3, _ = torch.load(f"{folder}/graph")
    g.ndata["residue_id"] = torch.tensor([-1] * ligand.GetNumAtoms() + residue)
    g3.ndata["residue_id"] = g.ndata["residue_id"].clone()
    return g, g3


def build(item):
    try:
        return item[0], *make_graph(*item), float(item[1])
    except Exception as error:
        return item[0], f"{type(error).__name__}: {error}"


def load(split):
    """[(pdb_id, covalent graph, interaction graph, pK)]."""
    return torch.load(CACHE / f"{split}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    for split in args.split:
        rows = common.membership(split)
        with Pool(args.workers) as pool:
            built = pool.map(build, zip(rows.pdb_id, rows.y), chunksize=4)
        torch.save([b for b in built if len(b) == 4], CACHE / f"{split}.pt")
        print(split, sum(len(b) == 4 for b in built), "graphs; skipped:", [b for b in built if len(b) == 2])
