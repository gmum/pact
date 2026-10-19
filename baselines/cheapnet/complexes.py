import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

import paths
from baselines import common

sys.path.insert(0, str(paths.UPSTREAM / "CheapNet/cross_dataset"))
from preprocessing import generate_complex, generate_pocket

os.environ["PATH"] = f"{Path(sys.executable).parent}:{os.environ['PATH']}"
STAGE = paths.WORK / "cheapnet" / "complexes"


def prepare(job):
    """Upstream's preprocessing of one complex, staged in its own folder; `mol2` replaces the deposited ligand."""
    name, pdb_id, y, mol2 = job
    folder = STAGE / name / name
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / f"{name}_protein.pdb").exists():
        (folder / f"{name}_protein.pdb").symlink_to(common.protein_file(pdb_id))
    if not (folder / f"{name}_ligand.mol2").exists():
        if mol2 is None:
            (folder / f"{name}_ligand.mol2").symlink_to(common.ligand_file(pdb_id).with_suffix(".mol2"))
        else:
            (folder / f"{name}_ligand.mol2").write_text(mol2)
    generate_pocket(str(folder.parent), distance=5)
    generate_complex(str(folder.parent), pd.DataFrame({"pdbid": [name], "-logKd/Ki": [y]}), distance=5)
    return None if (folder / f"{name}_5A.rdkit").exists() else name


def jobs(splits):
    """prepare's jobs; with the test split also the rigid moves of the cohort's first draw."""
    out = []
    for split in splits:
        rows = common.membership(split)
        out += [(p, p, y, None) for p, y in zip(rows.pdb_id, rows.y)]
    if "test" in splits:
        y = common.membership("test").set_index("pdb_id").y
        out += [(f"{p}_m{draw}", p, y[p], text)
                for p in common.cohort(first_draw=True) for draw, text in enumerate(common.moved_mol2(p))]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    todo = jobs(args.split)
    with Pool(args.workers) as pool:
        failed = [f for f in pool.map(prepare, todo, chunksize=4) if f]
    print(len(todo) - len(failed), "complexes prepared; failed:", failed)
