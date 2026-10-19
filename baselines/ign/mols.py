import argparse
import pickle
from multiprocessing import Pool

import paths
from baselines import common, rigid

MOLS = paths.WORK / "ign" / "mols"


def export(job):
    """Pickle (ligand, pocket, residue id of each pocket atom) as <name>.pkl."""
    name, pdb_id, shift = job
    try:
        ligand = common.read_ligand(pdb_id)
        if shift is not None:
            ligand = common.translated(ligand, shift)
        pocket, residue = common.pocket_mol(pdb_id, ligand.GetConformer().GetPositions())
        with open(MOLS / f"{name}.pkl", "wb") as f:
            pickle.dump((ligand, pocket, residue), f, protocol=4)
    except Exception as error:
        return name, f"{type(error).__name__}: {error}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    MOLS.mkdir(parents=True, exist_ok=True)
    jobs = [(p, p, None) for split in args.split for p in common.membership(split).pdb_id]
    if "test" in args.split:
        jobs += [(key, key, None) for key in common.external()]
        jobs += [(f"{p} {draw}", p, 0.10 * d) for p, ds in rigid.translations(common.cohort()).items()
                 for draw, d in enumerate(ds)]
    with Pool(args.workers) as pool:
        failed = [f for f in pool.map(export, jobs, chunksize=4) if f]
    print(len(jobs) - len(failed), "exported; failed:", failed)
