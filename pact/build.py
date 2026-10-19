"""Builds the data folder (`$PACT_DATA`) from PDBbind v2020, CASF-2016 and the public sources."""
import hashlib
import json
import math
import pickle
import random
import time
import zipfile
from io import StringIO
from multiprocessing import Pool

import pandas as pd
import prolif as plf
import torch
from Bio.PDB import PDBParser
from rdkit import Chem

import paths
from pact.featurise import METALS, graph, prepare
from pact.paper import cohort, mmp_pairs

DATA, SOURCES = paths.DATA, paths.SOURCES
FAMILIES = {"Hydrophobic": "hydrophobic", "HBDonor": "hbond", "HBAcceptor": "hbond", "VdWContact": "vdw",
            "PiStacking": "aromatic_proximity", "CationPi": "cationic_aromatic_proximity",
            "PiCation": "cationic_aromatic_proximity", "Anionic": "ionic", "Cationic": "ionic",
            "XBDonor": "halogen_acceptor_proximity", "MetalAcceptor": "metal", "MetalDonor": "metal"}
FINGERPRINT = plf.Fingerprint(list(FAMILIES), count=True, vicinity_cutoff=6.5,
                              parameters={"VdWContact": {"preset": "rdkit"}})
LABEL_RUN = {"prolif": "2.2.1", "vicinity": 6.5,
             "interactions": ["Hydrophobic", "HBDonor", "HBAcceptor", "PiStacking", "Anionic", "Cationic", "CationPi",
                              "PiCation", "VdWContact", "XBDonor", "XBAcceptor", "MetalAcceptor", "MetalDonor"]}
LABEL_SCHEMAS = ("independent-prolif-labels-v1", "independent-prolif-labels-v2-sanitized-receptor",
                 "independent-prolif-labels-v3-sanitized-receptor-negative-residues")
NOT_SCORED = {"LINKER": set("1aku 1akv 1bm6 1bsk 1c5o 1c5p 1c7e 1czo 1d04 1f5k 1pxo 1zzz 3hkt 3qfy 3qfz 3t83 4pft 4x6h "
                            "4yb6 4yk0 5fou 5fox 5fpk 5mft 5mng 5mnh 5mo0 5moq 5ot3 6cjv".split()),
              "CheapNet": {"3daz", "4x6h", "6rvf", "6rvk", "6rvl", "6rw1"}, "CENsible": {"4igt", "4o3c", "5ng9"}}
EXTERNAL = {"BDB2020+": ("BDB2020+/BDB2020+.csv", "pdbid", "pKa", "BDB2020+/dataset/{}/ligand.sdf",
                         "BDB2020+/dataset/{}/protein.pdb"),
            "EGFR": ("EGFR/info.csv", "pdbids", "value", "EGFR/ligand_addH/{}_with_H.sdf", "EGFR/protein/{}.pdb"),
            "Mpro": ("mpro/info.csv", "pdbid", "pKa_full", "mpro/{}/ligand.sdf", "mpro/{}/protein.pdb")}
ACIDS = [Chem.MolFromSmarts(s) for s in ("[OX2H1][CX3]=[OX1]", "[OX2H1]P", "[OX2H1]S(=O)=O", "[nX3H1]1nnnc1")]
EDITS = {"deprot_one_acid": (ACIDS, -1), "deprot_all_acids": (ACIDS, -1),
         "neutral_cations": ([Chem.MolFromSmarts("[NX4+;!H0]")], 0),
         "protonated_bases": ([Chem.MolFromSmarts("[NX3;H0,H1,H2;!$(N[C,S]=[O,S,N]);!$(N-a);!$([N+])]")], 1)}
IONS = {"CA", "ZN", "NA", "MN", "CL", "MG", "NI", "HG"}


def call(task):
    function, args = task
    return pickle.dumps(function(*args))


def parallel(function, items):
    """function(*item) for each item, a process per core on one thread each, so cutoff distances round the same way.
    Results come back pickled, as containers have little shared memory."""
    with Pool(initializer=torch.set_num_threads, initargs=(1,)) as pool:
        return [pickle.loads(result) for result in pool.imap(call, [(function, item) for item in items])]


def sdf(path, sanitize=False):
    """The first molecule RDKit reads from an SDF file, hydrogens kept; None if it reads none."""
    return next((mol for mol in Chem.SDMolSupplier(str(path), sanitize=sanitize, removeHs=False) if mol is not None),
                None)


def mol2(text):
    """(name, molecule) of each molecule RDKit reads from a mol2 file's text, hydrogens kept."""
    for block in text.split("@<TRIPOS>MOLECULE")[1:]:
        mol = Chem.MolFromMol2Block("@<TRIPOS>MOLECULE" + block, sanitize=False, removeHs=False)
        if mol is not None:
            yield block.strip().split("\n")[0].strip(), mol


def pdbbind(pdb, y):
    folder = paths.PDBBIND / pdb
    return graph(pdb, sdf(folder / f"{pdb}_ligand.sdf"), folder / f"{pdb}_protein.pdb", y)


def lp_table():
    return pd.read_csv(DATA / "lp_pdbbind/LP_PDBBind.csv", index_col=0).sort_index()


def lp_split(name):
    """The pK of LP-PDBbind's train (CL1), val or test (CL2) complexes, covalent ones left out."""
    table = lp_table()
    return table.value[(table.new_split == name) & table["CL1" if name == "train" else "CL2"] & ~table.covalent]


def lp():
    """LP-PDBbind's table, and the graphs of its train, val and test complexes."""
    (DATA / "lp_pdbbind").mkdir(parents=True, exist_ok=True)
    (DATA / "lp_pdbbind/LP_PDBBind.csv").write_bytes(b"pdb_id" + (SOURCES / "LP_PDBBind.csv").read_bytes())
    for name in "train", "val", "test":
        pk = lp_split(name)
        torch.save({"graphs": parallel(pdbbind, zip(pk.index, pk))}, DATA / f"lp_pdbbind/{name}_all.pt")


def cohorts():
    """The test-complex cohorts the comparisons use."""
    test = torch.load(DATA / "lp_pdbbind/test_all.pt", weights_only=False)["graphs"]
    pignet2 = [g for g in test if sdf(paths.PDBBIND / g.pdb_id / f"{g.pdb_id}_ligand.sdf", sanitize=True) is not None]
    contacted = [g for g in test if (g.residue_id[g.contact_edge_index].unique() >= 0).sum() >= 8]
    scored = {g.pdb_id for g in pignet2}
    moves = [pdb for pdb in pd.read_csv(DATA / "lp_pdbbind/LP_PDBBind.csv").pdb_id if pdb in scored]
    random.Random(0).shuffle(moves)
    lists = {"ids_2133": [g for g in test if not any(g.pdb_id in ids for ids in NOT_SCORED.values())],
             "ids_pignet_intersect_1862": pignet2,
             "sparsity_1860": [g for g in pignet2 if g.pdb_id not in NOT_SCORED["CheapNet"]],
             "ids_250": cohort(test, 250),
             "ids_250_first_draw": cohort(contacted, 250),
             "ids_600_pignet": cohort(pignet2, 600)}
    (DATA / "cohorts").mkdir(exist_ok=True)
    for name, graphs in lists.items():
        (DATA / f"cohorts/{name}.txt").write_text("".join(f"{g.pdb_id}\n" for g in graphs))
    (DATA / "cohorts/ids_600_pignet_moves.txt").write_text("".join(f"{pdb}\n" for pdb in sorted(moves[:600])))


def cleansplit():
    """PDBbind CleanSplit (GEMS): its table, and the graphs of its five-fold pool and of CASF-2016."""
    split = json.loads((SOURCES / "PDBbind_data_split_cleansplit.json").read_text())
    universe = sorted(set().union(*split.values()))
    table = lp_table().loc[universe, ["smiles", "seq", "value", "covalent", "resolution", "date"]]
    for k in range(5):
        fold = json.loads((SOURCES / f"PDBbind_cleansplit_train_val_split_f{k}.json").read_text())
        member = dict.fromkeys(fold["train"], "train") | dict.fromkeys(fold["validation"], "val")
        table[f"fold{k}"] = [member.get(pdb, "") for pdb in universe]
    table["eval_set"] = ["+".join(s for s in ("casf2016", "casf2013") if pdb in split[s]) for pdb in universe]
    for name in "casf2016_indep", "casf2013_indep":
        table[name] = table.index.isin(split[name])
    table = table[table.smiles.notna()]
    (DATA / "cleansplit").mkdir(exist_ok=True)
    table.rename_axis("pdb_id").reset_index().to_csv(DATA / "cleansplit/CleanSplit.csv", index=False)
    pool = table.index[(table[[f"fold{k}" for k in range(5)]] != "").any(axis=1)]
    ids = list(dict.fromkeys([*pool, *table.index[table.eval_set.str.contains("casf2016")]]))
    torch.save({"graphs": dict(zip(ids, parallel(pdbbind, zip(ids, table.value[ids]))))},
               DATA / "cleansplit/cleansplit_all.pt")


def external_graph(code, ligand, protein, y):
    return graph(code, sdf(ligand), protein, y, pocket_burial=True)


def external():
    """LP-PDBbind's external sets BDB2020+, EGFR and Mpro: graphs and measured pK."""
    graphs, targets = {}, []
    for name, (table, code, target, ligand, protein) in EXTERNAL.items():
        table = pd.read_csv(SOURCES / table).astype({code: str})
        graphs[name] = parallel(external_graph, [(c, SOURCES / ligand.format(c), SOURCES / protein.format(c), y)
                                                 for c, y in zip(table[code], table[target])])
        targets.append(pd.DataFrame({"benchmark": name, "pdb_id": table[code], "target": table[target]}))
    (DATA / "external").mkdir(exist_ok=True)
    torch.save(graphs, DATA / "external/graphs.pt")
    pd.concat(targets).to_csv(DATA / "external/targets.csv", index=False)


def heavy(mol, atoms):
    """The heavy atoms among `atoms`, a hydrogen standing for its heavy neighbour."""
    found = set()
    for atom in map(mol.GetAtomWithIdx, map(int, atoms)):
        candidates = [atom] if atom.GetAtomicNum() > 1 else atom.GetNeighbors()
        found.update(a.GetIdx() for a in candidates if a.GetAtomicNum() > 1)
    return sorted(found)


def takes_part(interaction, atom):
    """Halogen bonds count the ligand's halogens, pi interactions its aromatic atoms, metal donors its metals."""
    if interaction == "XBDonor":
        return atom.GetAtomicNum() in (17, 35, 53)
    if interaction in ("PiStacking", "PiCation"):
        return atom.GetIsAromatic()
    return interaction != "MetalDonor" or atom.GetAtomicNum() in METALS


def protein_mol(path, sanitize=True):
    """A protein as RDKit reads it, hydrogens kept; if RDKit cannot sanitise it, only its rings are found."""
    mol = Chem.MolFromPDBFile(str(path), removeHs=False, sanitize=sanitize)
    return mol or prepare(Chem.MolFromPDBFile(str(path), removeHs=False, sanitize=False), charges=False)


def receptor(protein):
    """The protein as a ProLIF molecule; ProLIF keeps residue numbers unsigned, so negative ones are moved up."""
    protein = Chem.Mol(protein)
    for atom in protein.GetAtoms():
        info = atom.GetPDBResidueInfo()
        if info.GetResidueNumber() < 0:
            info.SetResidueNumber(1_000_000 - info.GetResidueNumber())
    return plf.Molecule(protein)


def interactions(ligand, protein):
    """(family, ligand heavy-atom ordinal, residue, protein atom) for each ligand atom of each interaction ProLIF finds
    between a prepared ligand and a receptor(), hydrogen bonds to water left out."""
    ordinal = {atom.GetIdx(): i for i, atom in enumerate(a for a in ligand.GetAtoms() if a.GetAtomicNum() > 1)}
    for event in FINGERPRINT.generate(plf.Molecule.from_rdkit(Chem.Mol(ligand)), protein, metadata=True).interactions():
        family, parents = FAMILIES[event.interaction], event.metadata["parent_indices"]
        if family == "hbond" and event.protein.name in ("HOH", "WAT", "H2O"):
            continue
        protein_atom = heavy(protein, parents["protein"])[0]
        for atom in heavy(ligand, parents["ligand"]):
            if takes_part(event.interaction, ligand.GetAtomWithIdx(atom)):
                yield family, ordinal[atom], str(event.protein), protein_atom


def target_poses(pdb):
    """Saves the graphs of a CASF-2016 target's redocked poses and crystal pose, and returns their interactions."""
    folder = paths.CASF / "coreset" / pdb
    poses = [*mol2((paths.CASF / f"decoys_docking/{pdb}_decoys.mol2").read_text()),
             (f"{pdb}_ligand", next(mol2((folder / f"{pdb}_ligand.mol2").read_text()))[1])]
    torch.save({"graphs": [graph(code, mol, folder / f"{pdb}_protein.pdb", 0.0) for code, mol in poses]},
               DATA / f"poses/casf_docking/{pdb}.pt")
    protein = receptor(protein_mol(folder / f"{pdb}_protein.pdb"))
    return [(pdb, code, *event) for code, mol in poses for event in sorted({e[:3] for e in interactions(mol, protein)})]


def poses():
    """CASF-2016's redocked poses: graphs, ProLIF interactions and RMSD to the crystal pose."""
    docking = paths.CASF / "decoys_docking"
    ids = sorted(path.name.split("_")[0] for path in docking.glob("*_decoys.mol2"))
    (DATA / "poses/casf_docking").mkdir(parents=True, exist_ok=True)
    events = [event for found in parallel(target_poses, [(pdb,) for pdb in ids]) for event in found]
    events = pd.DataFrame(events, columns=["pdb_id", "code", "family", "atom", "residue"])
    events.to_csv(DATA / "poses/pose_plif.csv", index=False)
    rmsd = [pd.read_csv(path, sep=r"\s+", skiprows=1, names=["code", "rmsd"]).assign(pdb_id=path.name.split("_")[0])
            for path in sorted(docking.glob("*_rmsd.dat"))]
    pd.concat(rmsd, ignore_index=True).to_csv(DATA / "poses/casf_rmsd.csv", index=False)


def without_ligand(pdb):
    """A 3D-MMP complex's ATOM records and ions, without its ligand, water and buffer."""
    keep = ("ATOM  ", "TER   ", "END   ", "ENDMDL")
    return "".join(line for line in pdb.splitlines(keepends=True)
                   if line[:6] in keep or line[:6] == "HETATM" and line[17:20].strip() in IONS) + "END\n"


def mmp_graph(pdb, ligand, protein, y):
    return graph(pdb, next(mol2(ligand))[1], StringIO(protein), y)


def mmp():
    """The 3D matched molecular pairs (Kalinowsky et al. 2018): the article's table of pairs, and the graphs of their
    structures with the measured pK."""
    archive = SOURCES / "ao7b01194_si_002.zip"
    (DATA / "mmp").mkdir(exist_ok=True)
    (DATA / "mmp/pairs.csv").write_bytes(zipfile.Path(archive, "Kalinowsky_etal_3D-MMP_dataset.csv").read_bytes())
    pk = {}
    for pair, *affinities in mmp_pairs()[["ID_pair", "Affinity_L", "Affinity_R"]].itertuples(index=False):
        for pdb, affinity in zip(pair.lower().split("_"), affinities):
            pk.setdefault(pdb, round(6 - math.log10(affinity), 4))
    folder = zipfile.Path(archive, "MMP_Dataset_Structure_File_Kalinowsky_etal/")
    items = [(pdb, (folder / f"{pdb.upper()}.mol2").read_text(),
              without_ligand((folder / f"{pdb.upper()}.pdb").read_text()), y) for pdb, y in sorted(pk.items())]
    torch.save(parallel(mmp_graph, items), DATA / "mmp/mmp3d_graphs.pt")


def drop_hydrogen(mol, i):
    atom = mol.GetAtomWithIdx(i)
    hydrogen = next((n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() == 1), None)
    if hydrogen is not None:
        mol.RemoveAtom(hydrogen)
    elif atom.GetNumExplicitHs():
        atom.SetNumExplicitHs(atom.GetNumExplicitHs() - 1)
    else:
        return False
    return True


def protonated(mol, state):
    """The ligand with one acid or every acid deprotonated, its ammonium groups neutralised or its amines protonated;
    None if it has no such group. Only hydrogens and charges change, so the heavy atoms keep their coordinates."""
    patterns, charge = EDITS[state]
    edited, changed = Chem.RWMol(mol), False
    for i in [match[0] for pattern in patterns for match in mol.GetSubstructMatches(pattern)]:
        if charge == 1:
            edited.GetAtomWithIdx(i).SetNumExplicitHs(edited.GetAtomWithIdx(i).GetNumExplicitHs() + 1)
        elif not drop_hydrogen(edited, i):
            continue
        atom = edited.GetAtomWithIdx(i)
        atom.SetFormalCharge(charge)
        if charge:
            atom.SetNoImplicit(True)
        changed = True
        if state == "deprot_one_acid":
            break
    if not changed:
        return None
    edited = edited.GetMol()
    Chem.SanitizeMol(edited)
    return edited


def states(pdb):
    """A test ligand as deposited ("rebuilt") and in each protonation state it has; empty if RDKit cannot sanitise
    it."""
    mol = sdf(paths.PDBBIND / pdb / f"{pdb}_ligand.sdf", sanitize=True)
    if mol is None:
        return {}
    return {"rebuilt": mol} | {state: edited for state in EDITS if (edited := protonated(mol, state)) is not None}


def ionisable(mol):
    """Minus a molecule's total formal charge and minus its nitrogens and oxygens: the order in which ligands join the
    protonation cohort."""
    atoms = list(mol.GetAtoms())
    return -sum(abs(atom.GetFormalCharge()) for atom in atoms), -sum(atom.GetAtomicNum() in (7, 8) for atom in atoms)


def state_graphs(pdb, y):
    return {state: graph(pdb, mol, paths.PDBBIND / pdb / f"{pdb}_protein.pdb", y) for state, mol in states(pdb).items()}


def protonation():
    """Graphs of test ligands as deposited and in their other protonation states, most charged first, until each
    state has 66 ligands."""
    pk, count, chosen = lp_split("test"), dict.fromkeys(EDITS, 0), []
    ligands = {pdb: found for pdb in pk.index if len(found := states(pdb)) > 1}
    for pdb in sorted(ligands, key=lambda pdb: ionisable(ligands[pdb]["rebuilt"])):
        edits = [state for state in ligands[pdb] if state != "rebuilt"]
        if any(count[state] < 66 for state in edits):
            chosen.append(pdb)
            for state in edits:
                count[state] += 1
    chosen.sort()
    (DATA / "protonation").mkdir(exist_ok=True)
    torch.save(dict(zip(chosen, parallel(state_graphs, [(pdb, pk[pdb]) for pdb in chosen]))),
               DATA / "protonation/states.pt")


def residue_name(residue):
    hetero, number, insertion = residue.id
    return (f"{residue.get_parent().id.strip() or '_'}:{residue.resname.strip().upper()}:{number}:"
            f"{insertion.strip() or '_'}:{hetero.strip() or '_'}")


def residue_key(chain, name, number, insertion):
    return chain.strip(), name.strip().upper(), number, insertion.strip()


def first_run(folder):
    """Whether the paper's ProLIF labels of a complex come from the first of three runs, the one that read the receptor
    without sanitising it. The paper read the run whose cached file came first by name, a hash of the run and its
    inputs."""
    inputs = {"ligand": hashlib.sha256((folder / f"{folder.name}_ligand.sdf").read_bytes()).hexdigest(),
              "protein": hashlib.sha256((folder / f"{folder.name}_protein.pdb").read_bytes()).hexdigest()}
    names = [hashlib.sha256(json.dumps({**LABEL_RUN, **inputs, "schema": schema}, sort_keys=True).encode())
             .hexdigest()[:16] for schema in LABEL_SCHEMAS]
    return min(names) == names[0]


def label(pdb, pocket):
    """A test complex's ProLIF labels, as (pdb_id, family, ligand heavy-atom ordinal, residue name), and the names of
    its pocket's residues (graph residue ids); the original residue map lacks the ligands RDKit cannot sanitise without
    hydrogens. Only the last label run read proteins with negative residue numbers."""
    folder = paths.PDBBIND / pdb
    residues = list(next(PDBParser(QUIET=True).get_structure("", folder / f"{pdb}_protein.pdb").get_models())
                    .get_residues())
    ligand = prepare(sdf(folder / f"{pdb}_ligand.sdf"))
    protein = protein_mol(folder / f"{pdb}_protein.pdb", any(r.id[1] < 0 for r in residues) or not first_run(folder))
    names = {residue_key(r.get_parent().id, r.resname, *r.id[1:]): residue_name(r) for r in residues}
    labels = set()
    for family, atom, _, protein_atom in interactions(ligand, receptor(protein)):
        info = protein.GetAtomWithIdx(protein_atom).GetPDBResidueInfo()
        key = residue_key(info.GetChainId(), info.GetResidueName(), info.GetResidueNumber(), info.GetInsertionCode())
        labels.add((pdb, family, atom, names[key]))
    try:
        Chem.RemoveHs(ligand)
    except Chem.MolSanitizeException:
        return sorted(labels), None
    return sorted(labels), {str(i): residue_name(residues[i]) for i in pocket}


def prolif():
    """ProLIF labels of the test complexes and the names of their residues."""
    test = torch.load(DATA / "lp_pdbbind/test_all.pt", weights_only=False)["graphs"]
    done = parallel(label, [(g.pdb_id, g.residue_id[g.residue_id >= 0].unique().tolist()) for g in test])
    labels = pd.DataFrame([row for rows, _ in done for row in rows], columns=["pdb_id", "family", "atom", "residue"])
    (DATA / "prolif").mkdir(exist_ok=True)
    labels.to_csv(DATA / "prolif/labels.csv", index=False)
    names = {graph.pdb_id: residues for graph, (_, residues) in zip(test, done) if residues is not None}
    (DATA / "prolif/residue_map.json").write_text(json.dumps(names))


def build():
    began = time.time()
    for step in lp, cohorts, cleansplit, external, poses, mmp, protonation, prolif:
        step()
        print(f"{step.__name__}: done after {time.time() - began:.0f} s", flush=True)
