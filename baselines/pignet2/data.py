import argparse
import sys
from multiprocessing import Pool

import torch

import paths
from baselines import common

sys.path[:0] = [str(paths.UPSTREAM / "PIGNet2/src"), str(paths.UPSTREAM / "PIGNet2/dataset/preprocess")]
from data.data import complex_to_data
from generate_data import extract_binding_pocket, read_mols

CACHE = paths.WORK / "pignet2"


def make_graph(pdb_id, y):
    ligand = next(m for m in read_mols(common.ligand_file(pdb_id)) if m)
    pocket = extract_binding_pocket(ligand, common.protein_file(pdb_id), distance=6.0)
    if pocket is None:
        raise ValueError("empty pocket")
    return complex_to_data(ligand, pocket, y, pdb_id, (0.5, 5.0))


def build(item):
    try:
        return make_graph(*item)
    except Exception as error:
        return item[0], f"{type(error).__name__}: {error}"


def load(split):
    return torch.load(CACHE / f"{split}.pt", weights_only=False)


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
        torch.save([g for g in built if not isinstance(g, tuple)], CACHE / f"{split}.pt")
        print(split, sum(not isinstance(g, tuple) for g in built), "graphs; skipped:",
              [g for g in built if isinstance(g, tuple)])
