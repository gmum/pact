import argparse
import sys
from multiprocessing import Pool

import torch
from torch_geometric.data import Data
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage

import paths
from baselines import common

sys.path.insert(0, str(paths.UPSTREAM / "CheapNet/cross_dataset"))
from dataset_CheapNet import mols2graphs

CACHE = paths.WORK / "cheapnet"
STAGE = CACHE / "complexes"
torch.serialization.add_safe_globals([Data, DataEdgeAttr, DataTensorAttr, GlobalStorage])


def make_graph(name, pdb_id, y):
    folder = STAGE / name / name
    mols2graphs(str(folder / f"{name}_5A.rdkit"), y, str(folder / "graph.pyg"), dis_threshold=5)
    graph = torch.load(folder / "graph.pyg")
    n = int((graph.split == 0).sum())
    graph.residue_id = torch.tensor([-1] * n + common.residue_of(pdb_id, graph.pos[n:], folder / "Pocket_5A.pdb"))
    graph.pdb_id = name
    return graph


def build(item):
    try:
        return make_graph(*item)
    except Exception as error:
        return item[0], f"{type(error).__name__}: {error}"


def load(split):
    return torch.load(CACHE / f"{split}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    for split in args.split:
        rows = common.membership(split)
        with Pool(args.workers) as pool:
            built = pool.map(build, zip(rows.pdb_id, rows.pdb_id, rows.y), chunksize=4)
        torch.save([g for g in built if not isinstance(g, tuple)], CACHE / f"{split}.pt")
        print(split, sum(not isinstance(g, tuple) for g in built), "graphs; skipped:",
              [g for g in built if isinstance(g, tuple)])
