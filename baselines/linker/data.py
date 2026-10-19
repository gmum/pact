import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

import paths
from baselines import common

ROOT = paths.WORK / "linker"
RELEASE = Path(os.environ.get("LINKER_DATA", paths.ROOT.parent / "linker-data")).resolve()
LP = ROOT / "data/LP_PDBBind"
METADATA = [f"{kind}_metadata_pdb_2020_general.csv" for kind in ("complex", "ligand", "protein")]


def link(target, source):
    if not target.is_symlink() and not target.exists():
        target.symlink_to(source)


def stage():
    """The working folder: upstream's code, checkmol, the release and the cohort's LP_PDBBind.csv."""
    upstream = paths.UPSTREAM / "LINKER"
    LP.mkdir(parents=True, exist_ok=True)
    for name in ("model", "featurizer", "preprocessing", "run"):
        link(ROOT / name, upstream / name)
    shutil.copytree(upstream / "dataloader", ROOT / "dataloader", dirs_exist_ok=True)
    loader = ROOT / "dataloader/dataloader.py"
    loader.write_text(re.sub(r"glob\('\S*/data/PDBBind_PKL/\*'\)", "glob('data/PDBBind_PKL/*')", loader.read_text()))
    link(ROOT / "pyCheckmol", upstream / "pyCheckmol/pyCheckmol")
    shutil.copy(upstream / "utils.py", ROOT / "utils.py")
    for name in ("checkpoints", "logs", "bin", "evaluation", "data/PDBBind_PKL", "datapreprocessed/PDBBindFeature"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    shutil.copy(upstream / "pyCheckmol/bin/checkmol", ROOT / "bin/checkmol")
    (ROOT / "bin/checkmol").chmod(0o755)
    for name in METADATA + ["complexes", "proteins"]:
        link(LP / name, RELEASE / name)
    for folder in (RELEASE / "ligands").iterdir():
        (LP / "ligands" / folder.name).mkdir(parents=True, exist_ok=True)
        for mol in folder.glob("*.mol"):
            link(LP / "ligands" / folder.name / mol.name, mol)
    table = pd.read_csv(paths.need("lp_pdbbind/LP_PDBBind.csv"), index_col=0)
    table.index = table.index.astype(str).str.lower()
    cohort = [table.loc[common.membership(s).pdb_id].assign(new_split=s) for s in ("train", "val", "test")]
    pd.concat(cohort).to_csv(LP / "LP_PDBBind.csv")


def run(script, *args):
    env = {**os.environ, "PATH": f"{ROOT / 'bin'}{os.pathsep}{os.environ['PATH']}"}
    subprocess.run([sys.executable, "-B", script, *args], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    stage()
    run("preprocessing/PDBBindProcessor.py",
        "--complex_metadata", f"./data/LP_PDBBind/{METADATA[0]}",
        "--ligand_metadata", f"./data/LP_PDBBind/{METADATA[1]}",
        "--protein_metadata", f"./data/LP_PDBBind/{METADATA[2]}",
        "--main_dataset", "./data/LP_PDBBind/LP_PDBBind.csv",
        "--ligand_folder", "./data/LP_PDBBind/ligands",
        "--complex_folder", "./data/LP_PDBBind/complexes",
        "--output_csv", "./data/LP_PDBBind/LP_PDBBind_Merged.csv",
        "--pkl_folder", "./data/PDBBind_PKL")
    for featurizer in ("drug", "protein"):
        run(f"featurizer/{featurizer}_featurizer.py", "--input_dir", "data/PDBBind_PKL", "--data_name", "PDBBind",
            "--output_dir", "datapreprocessed/PDBBindFeature")
