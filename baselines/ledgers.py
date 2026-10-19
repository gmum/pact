import pandas as pd

COLUMNS = {
    "predictions": ["seed", "set", "pdb_id", "y", "y_hat"],
    "residues": ["seed", "pdb_id", "residue", "score"],
    "removals": ["seed", "pdb_id", "rule", "k", "claimed", "observed"],
    "moves": ["seed", "pdb_id", "rms", "draw", "residue", "score", "y_hat"],
    "contacts": ["seed", "pdb_id", "ligand_atom", "residue", "score"],
    "channels": ["seed", "pdb_id", "ligand_atom", "residue", "channel", "score"],
}


def write(frame, method, kind, root):
    path = root / method / f"{kind}.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[COLUMNS[kind]].to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
