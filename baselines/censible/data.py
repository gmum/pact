import json
import os
import re
import subprocess
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

import paths

ROOT = paths.WORK / "censible"
OBABEL, SMINA = os.environ.get("OBABEL", "obabel"), os.environ.get("SMINA", "smina")


def pk(binding):
    """Upstream's step 3: the pK of a measurement such as "Kd=6.5uM", or None if it is not exact."""
    text = binding.replace("~", "=").replace("<=", "<")
    if ">" in text:
        return None
    if "<" in text and ("nM" in text or "pM" in text or "uM" in text and float(text.split("<")[1].split("uM")[0]) < 1):
        text = text.replace("<", "=")
    if "=" not in text:
        return None
    value = text.split("=")[1]
    for unit, power in (("mM", "e-3"), ("uM", "e-6"), ("nM", "e-9"), ("pM", "e-12"), ("fM", "e-15")):
        value = value.replace(unit, power)
    return f"{-np.log10(float(value)):.6f}"


def obabel(text, kind, *options):
    return subprocess.run([OBABEL, f"-i{kind}", f"-o{kind}", *options], input=text, capture_output=True, text=True,
                          check=True).stdout


def terms(receptor, ligand):
    """Step 4: smina's 349 precalculated terms for a receptor and a ligand file."""
    out = subprocess.run([SMINA, "--custom_scoring", paths.UPSTREAM / "CENsible/train/allterms.txt", "--score_only",
                          "-r", receptor, "-l", ligand], capture_output=True, text=True, check=True).stdout
    return re.findall(r"## [^N]\S+ (.*)", out)[0]


def prepare(pdb_id):
    """Steps 2 and 4 for one complex: its types line without the pK, or None if smina cannot score it."""
    source, folder = paths.PDBBIND / pdb_id, ROOT / pdb_id
    if not (folder / "ligand.mol2").exists():
        folder.mkdir(parents=True, exist_ok=True)
        lines = (source / f"{pdb_id}_protein.pdb").read_text().splitlines(keepends=True)
        dry = "".join(line for line in lines if "HOH" not in line)
        (folder / "receptor.pdb").write_text(obabel(obabel(dry, "pdb", "-d"), "pdb", "-p", "7"))
        (folder / "ligand.mol2").write_text(obabel((source / f"{pdb_id}_ligand.mol2").read_text(), "mol2", "-p", "7"))
    try:
        found = terms(folder / "receptor.pdb", folder / "ligand.mol2")
    except (subprocess.CalledProcessError, IndexError):
        return None
    return f"{found} {pdb_id}/receptor.gninatypes {pdb_id}/ligand.gninatypes"


def plan(scored):
    """The removal plan and moved ligands of the scored cohort complexes (common needs RDKit, which the censible
    environment lacks)."""
    from baselines import common

    generator = torch.Generator().manual_seed(20260905)
    out = {}
    for pdb_id in common.cohort(first_draw=True):
        near = common.contacts(pdb_id, common.read_ligand(pdb_id).GetConformer().GetPositions())
        ids = torch.tensor(sorted(near))
        random = [ids[torch.randperm(len(ids), generator=generator)[:5]].tolist() for _ in range(3)]
        if pdb_id not in scored:
            continue
        _, prepared = common.pdb_residues(ROOT / pdb_id / "receptor.pdb")
        keys = {}
        for r, (_, (chain, _, number, code)) in zip(common.residue_of(pdb_id, [a[0] for a in prepared]), prepared):
            keys.setdefault(r, set()).add((chain, number, code))
        out[pdb_id] = {"residues": {r: sorted(keys[r]) for r in sorted(near)}, "nearest": near[:5], "random": random}
        for draw, text in enumerate(common.moved_mol2(pdb_id)):
            (ROOT / pdb_id / f"ligand.m{draw}.mol2").write_text(obabel(text, "mol2", "-p", "7"))
    (ROOT / "plan.json").write_text(json.dumps(out))


if __name__ == "__main__":
    from baselines import common

    table = pd.read_csv(paths.need("lp_pdbbind/LP_PDBBind.csv"))
    binding = dict(zip(table.pdb_id.astype(str).str.strip().str.lower(), table["kd/ki"].astype(str)))
    splits = {split: common.membership(split).pdb_id.tolist() for split in ("train", "val", "test")}
    ids = [p for split in splits.values() for p in split if pk(binding[p])]
    with Pool() as pool:
        types = {p: f"{pk(binding[p])} {line}\n" for p, line in zip(ids, pool.map(prepare, ids)) if line}
    (ROOT / "all_cen.types").write_text("".join(types.values()))
    for split in ("train", "test"):
        (ROOT / f"lppdbbind{split}0_cen.types").write_text("".join(types[p] for p in splits[split] if p in types))
    plan(set(types) & set(splits["test"]))
