import argparse
import sys
from multiprocessing import Pool

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data

import paths
from baselines import common

sys.path.insert(0, str(paths.UPSTREAM / "GIGN/GIGN"))
from dataset_GIGN import atom_features

CACHE = paths.WORK / "gign"


def features(mol):
    graph = nx.Graph()
    atom_features(mol, graph)
    return np.stack([graph.nodes[i]["feats"].numpy() for i in range(mol.GetNumAtoms())]).astype(np.float32)


def bonds(mol):
    pairs = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    return np.array(pairs + [(j, i) for i, j in pairs], dtype=np.int64).reshape(-1, 2).T


def make_graph(pdb_id, y, ligand=None):
    """One complex; a given `ligand` replaces the deposited one, and the pocket is reselected around it."""
    ligand = common.read_ligand(pdb_id) if ligand is None else ligand
    ligand_pos = ligand.GetConformer().GetPositions()
    pocket, residue = common.pocket_mol(pdb_id, ligand_pos)
    pocket_pos = pocket.GetConformer().GetPositions()
    n = ligand.GetNumAtoms()
    a, b = np.asarray(ligand_pos, dtype=np.float32), np.asarray(pocket_pos, dtype=np.float32)
    i, j = np.nonzero(np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1, dtype=np.float32)) < common.CONTACT)
    if not len(i):
        raise ValueError("no protein-ligand edges")
    return Data(
        pdb_id=pdb_id,
        x=torch.from_numpy(np.concatenate([features(ligand), features(pocket)])),
        z=torch.tensor([atom.GetAtomicNum() for m in (ligand, pocket) for atom in m.GetAtoms()]),
        pos=torch.from_numpy(np.concatenate([a, b])) - torch.from_numpy(a).mean(0),
        edge_index_intra=torch.from_numpy(np.concatenate([bonds(ligand), bonds(pocket) + n], axis=1)),
        edge_index_inter=torch.from_numpy(np.stack([np.concatenate([i, j + n]), np.concatenate([j + n, i])])),
        split=torch.cat([torch.zeros(n), torch.ones(pocket.GetNumAtoms())]),
        residue_id=torch.tensor([-1] * n + residue),
        y=torch.tensor([float(y)]),
    )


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
        torch.save([g for g in built if isinstance(g, Data)], CACHE / f"{split}.pt")
        print(split, sum(isinstance(g, Data) for g in built), "graphs; skipped:",
              [g for g in built if isinstance(g, tuple)])
