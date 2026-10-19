import argparse
import random
import runpy
import subprocess
import sys
import tempfile
from multiprocessing import Pool

import molgrid
import numpy as np
import torch

import paths
from baselines.censible.data import ROOT


def gninatypes(line):
    """A types line's receptor and ligand as .gninatypes files: float32 coordinates and an int32 type per atom."""
    receptor, ligand = (ROOT / name for name in line.split()[-2:])
    if ligand.exists():
        return
    typer = molgrid.GninaIndexTyper()
    provider = molgrid.ExampleProvider(typer, typer, default_batch_size=1)
    with tempfile.NamedTemporaryFile("w", suffix=".types") as types:
        types.write(f"0 {receptor.with_suffix('.pdb')} {ligand.with_suffix('.mol2')}\n")
        types.flush()
        provider.populate(types.name)
    for path, molecule in zip((receptor, ligand), provider.next_batch()[0].coord_sets):
        atoms = np.zeros(molecule.size(), [("xyz", "<f4", 3), ("type", "<i4")])
        atoms["xyz"], atoms["type"] = molecule.coords.tonumpy(), molecule.type_index.tonumpy()
        atoms[atoms["type"] >= 0].tofile(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", help="default: $PACT_WORK/censible_seed<seed>")
    args, rest = parser.parse_known_args()
    if not (ROOT / "lig.molcache2").exists():
        with Pool() as pool:
            pool.map(gninatypes, (ROOT / "all_cen.types").read_text().splitlines())
        subprocess.run([sys.executable, paths.UPSTREAM / "gnina-scripts/create_caches2.py", "-c", "350",
                        "--recmolcache", "rec.molcache2", "--ligmolcache", "lig.molcache2", "-d", "./",
                        "all_cen.types"], cwd=ROOT, check=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    molgrid.set_random_seed(args.seed)
    upstream = paths.UPSTREAM / "CENsible"
    sys.path.insert(0, str(upstream))
    sys.argv = ["train.py", "--prefix", "lppdbbind", "--data_dir", str(ROOT),
                "--out_dir", args.out or str(paths.WORK / f"censible_seed{args.seed}"), *rest]
    runpy.run_path(str(upstream / "train/train.py"), run_name="__main__")
