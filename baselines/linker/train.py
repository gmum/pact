import argparse
import os
import random
import runpy
import sys

import numpy as np
import torch

from baselines.linker.data import LP, ROOT

FEATURES = ROOT / "datapreprocessed/PDBBindFeature"
INPUTS = ["--csv_path", str(LP / "LP_PDBBind_Merged.csv"), "--protein_emb_path", str(FEATURES / "protein_embeddings"),
          "--fg_instance_path", str(FEATURES / "fg_instance"), "--ligand_graph_path", str(FEATURES / "ligand_graph"),
          "--label_path", str(FEATURES / "label")]


def folder(seed):
    """The seed's working folder: what upstream reads is linked, what it writes is its own."""
    work = ROOT.parent / f"linker_seed{seed}"
    for name in ("model", "dataloader", "featurizer", "preprocessing", "run", "pyCheckmol", "data", "datapreprocessed",
                 "utils.py"):
        if not (work / name).is_symlink():
            work.mkdir(exist_ok=True)
            (work / name).symlink_to(ROOT / name)
    for name in ("checkpoints", "logs", "evaluation"):
        (work / name).mkdir(exist_ok=True)
    return work


def stage(seed, script, *argv):
    os.chdir(folder(seed))
    sys.path.insert(0, ".")
    sys.argv = [script, *argv]
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    seed = parser.parse_args().seed
    stage(seed, "run/run_LINKER.py", *INPUTS)
    stage(seed, "run/run_save_state.py", *INPUTS, "--checkpoint", "checkpoints/best_model.pt",
          "--save_dir", "evaluation/extracted_features")
    stage(seed, "run/run_Predictor.py", "--base_path", "evaluation/extracted_features", "--beta_value", "2")
