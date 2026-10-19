import math
from pathlib import Path

import numpy as np
import torch
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import AllChem, ChemicalFeatures, rdMolDescriptors
from torch_geometric.data import Data

RDLogger.DisableLog("rdApp.*")

PROTEIN, LIGAND, METAL = 0, 1, 3
HYDROGENS, CHARGE, PARTIAL, DONOR, ACCEPTOR, POSITIVE, NEGATIVE = 1, 2, 5, 6, 7, 9, 10
METALS = {12, 20, 25, 26, 27, 28, 29, 30}
AMINO_ACIDS = {name: i for i, name in enumerate(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(), 1)}
ROLES = {"Donor": 0, "Acceptor": 1, "Hydrophobe": 2, "LumpedHydrophobe": 2, "PosIonizable": 3, "NegIonizable": 4}
BONDS = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3, Chem.BondType.AROMATIC: 4}
FACTORY = ChemicalFeatures.BuildFeatureFactory(str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef"))
ELEMENTS = Chem.GetPeriodicTable()
RADII = np.array([0.0] + [ELEMENTS.GetRvdw(z) for z in range(1, 119)])

ANION = {HYDROGENS: 0, CHARGE: -0.5, PARTIAL: -0.5, DONOR: 0, ACCEPTOR: 1, NEGATIVE: 1}
GUANIDINIUM = {CHARGE: 1 / 3, PARTIAL: 1 / 3, DONOR: 1, ACCEPTOR: 0, POSITIVE: 1}
IONISED = {("ASP", "OD1"): ANION, ("ASP", "OD2"): ANION, ("GLU", "OE1"): ANION, ("GLU", "OE2"): ANION,
           ("ARG", "NE"): GUANIDINIUM, ("ARG", "NH1"): GUANIDINIUM, ("ARG", "NH2"): GUANIDINIUM,
           ("LYS", "NZ"): {HYDROGENS: 3, CHARGE: 1, PARTIAL: 1, DONOR: 1, ACCEPTOR: 0, POSITIVE: 1},
           ("PRO", "N"): {HYDROGENS: 0, DONOR: 0}}
METAL_FEATURES = [0, 0, 2, 0, 0, 2, 0, 0, 0, 1, 0, 0]


def sphere(points=128):
    """Points spread evenly over the unit sphere (a golden spiral)."""
    index = np.arange(points) + 0.5
    polar, azimuth = np.arccos(1.0 - 2.0 * index / points), np.pi * (1.0 + 5.0**0.5) * index
    return np.stack((np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar)), axis=1)


SPHERE = sphere()


def prepare(mol, charges=True):
    """Sanitise where RDKit can (else only find rings) and add Gasteiger charges, in place."""
    mol.UpdatePropertyCache(strict=False)
    try:
        Chem.SanitizeMol(mol)
    except Chem.MolSanitizeException:
        Chem.GetSymmSSSR(mol)
    if charges:
        AllChem.ComputeGasteigerCharges(mol)
    return mol


def roles(mol):
    """Donor, acceptor, hydrophobe, positive and negative flags of each atom, from RDKit's base features."""
    flags = [[0.0] * 5 for _ in range(mol.GetNumAtoms())]
    for feature in FACTORY.GetFeaturesForMol(mol):
        if feature.GetFamily() in ROLES:
            for atom in feature.GetAtomIds():
                flags[atom][ROLES[feature.GetFamily()]] = 1.0
    return flags


def atom_features(atom, flags):
    """Heavy neighbours, hydrogens, formal charge, ring, aromatic ring, Gasteiger charge, the five roles, halogen."""
    charge, partial = float(atom.GetFormalCharge()), float(atom.GetProp("_GasteigerCharge"))
    partial = partial if math.isfinite(partial) else charge
    return (sum(n.GetAtomicNum() > 1 for n in atom.GetNeighbors()), atom.GetTotalNumHs(includeNeighbors=True), charge,
            atom.IsInRing(), atom.IsInRing() and atom.GetIsAromatic(), max(-2.0, min(2.0, partial)), *flags,
            atom.GetAtomicNum() in (17, 35, 53))


def templates():
    """Atom features of each amino acid, from the middle residue of Gly-X-Gly, with ionised side chains."""
    out = {("ANY", "OXT"): [1, 0, -0.5, 0, 0, -0.5, 0, 1, 0, 0, 1, 0]}
    for name, code in zip(AMINO_ACIDS, "ARNDCQEGHILKMFPSTWYV"):
        mol = prepare(Chem.MolFromFASTA(f"G{code}G"))
        flags = roles(mol)
        for atom in mol.GetAtoms():
            info = atom.GetPDBResidueInfo()
            if info.GetResidueNumber() == 2:
                key = name, info.GetName().strip().upper()
                out[key] = list(atom_features(atom, flags[atom.GetIdx()]))
                for column, value in IONISED.get(key, {}).items():
                    out[key][column] = value
    return out


TEMPLATES = templates()


def descriptors(mol, atoms):
    """log(1 + heavy atoms) / 4; rotatable bonds, aromatic atoms and heteroatoms per heavy atom; charge / 3 and
    |charge| / 3."""
    try:
        rotatable = rdMolDescriptors.CalcNumRotatableBonds(Chem.RemoveHs(mol))
    except Chem.MolSanitizeException:
        rotatable = rdMolDescriptors.CalcNumRotatableBonds(mol)
    heavy, charge = len(atoms), sum(atom.GetFormalCharge() for atom in atoms)
    aromatic, hetero = sum(atom.GetIsAromatic() for atom in atoms), sum(atom.GetAtomicNum() != 6 for atom in atoms)
    return torch.tensor([math.log1p(heavy) / 4.0, rotatable / heavy, aromatic / heavy, hetero / heavy, charge / 3.0,
                         abs(charge) / 3.0])


def ligand_tensors(mol):
    """Atomic numbers, coordinates and features of the heavy atoms, their bonds (i, j, order) and the descriptors."""
    prepare(mol)
    flags = roles(mol)
    atoms = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]
    index = {atom.GetIdx(): i for i, atom in enumerate(atoms)}
    bonds = [(index[bond.GetBeginAtomIdx()], index[bond.GetEndAtomIdx()], BONDS.get(bond.GetBondType(), 0))
             for bond in mol.GetBonds() if bond.GetBeginAtomIdx() in index and bond.GetEndAtomIdx() in index]
    return (torch.tensor([atom.GetAtomicNum() for atom in atoms]),
            torch.tensor(mol.GetConformer().GetPositions()[list(index)], dtype=torch.float32),
            torch.tensor([atom_features(atom, flags[atom.GetIdx()]) for atom in atoms], dtype=torch.float32), bonds,
            descriptors(mol, atoms))


def protein_tensors(pdb):
    """Atomic numbers, coordinates, residue indices, amino acids, features and node types of the heavy atoms of amino
    acids and of the metal ions in a PDB file (or an open one)."""
    rows = []
    for index, residue in enumerate(next(PDBParser(QUIET=True).get_structure("", pdb).get_models()).get_residues()):
        name, amino_acid = residue.resname.strip().upper(), is_aa(residue, standard=False)
        for atom in residue.get_atoms():
            z = ELEMENTS.GetAtomicNumber((atom.element or atom.name[0]).strip().title())
            if z > 1 and amino_acid:
                key = atom.name.strip().upper()
                features = TEMPLATES.get((name, key), TEMPLATES.get(("ANY", key), [0] * 12))
                rows.append((z, atom.coord.tolist(), index, AMINO_ACIDS.get(name, 21), features, PROTEIN))
            elif z in METALS:
                rows.append((z, atom.coord.tolist(), index, 21, METAL_FEATURES, METAL))
    z, pos, residue, aa, features, kind = zip(*rows)
    return (torch.tensor(z), torch.tensor(pos), torch.tensor(residue), torch.tensor(aa),
            torch.tensor(features, dtype=torch.float32), torch.tensor(kind))


def surface(coords, radii, count):
    """Solvent-accessible surface (A^2) of the first `count` atoms, which every atom can occlude (Shrake-Rupley)."""
    expanded = radii + 1.4
    area = np.zeros(count)
    for i in range(count):
        near = np.linalg.norm(coords - coords[i], axis=1) < expanded[i] + expanded
        near[i] = False
        gap = np.linalg.norm((coords[i] + expanded[i] * SPHERE)[:, None] - coords[near], axis=2)
        area[i] = 4.0 * np.pi * expanded[i] ** 2 * (gap >= expanded[near]).all(axis=1).mean()
    return area


def burial(ligand_pos, ligand_z, ligand_features, protein_pos, protein_z):
    """Ligand surface buried by the protein atoms within 10 A, per ligand atom: (polar, nonpolar)."""
    ligand, protein = ligand_pos.double().numpy(), protein_pos.double().numpy()
    shell = np.linalg.norm(protein[:, None] - ligand, axis=2).min(axis=1) <= 10.0
    radii = RADII[np.concatenate((ligand_z.numpy(), protein_z.numpy()[shell]))]
    n = len(ligand)
    free, bound = surface(ligand, radii[:n], n), surface(np.concatenate((ligand, protein[shell])), radii, n)
    buried = np.clip(free - bound, 0, None)
    polar = ((ligand_features[:, DONOR] > 0) | (ligand_features[:, ACCEPTOR] > 0)).numpy()
    return torch.tensor(buried * polar, dtype=torch.float32), torch.tensor(buried * ~polar, dtype=torch.float32)


def graph(name, ligand, protein, y, pocket_burial=False):
    """One complex: the ligand's heavy atoms, then the residues with an atom within 6 A of the ligand and the metal ions
    within 3.6 A. `ligand` is an RDKit molecule (prepared here, in place), `protein` a PDB file. The ligand's buried
    surface is measured against the whole protein, or with `pocket_burial` (the external sets) against the pocket."""
    lz, lp, lf, bonds, ligand_descriptors = ligand_tensors(ligand)
    pz, pp, residue, aa, pf, kind = protein_tensors(protein)
    near = torch.cdist(pp, lp).amin(1)
    keep = ((kind == PROTEIN) & torch.isin(residue, residue[(kind == PROTEIN) & (near <= 6.0)].unique())
            | (kind == METAL) & (near <= 3.6))
    n, z, pocket = len(lz), torch.cat((lz, pz[keep])), pp[keep]
    pos = torch.cat((lp, pocket)) - lp.mean(0)
    polar, nonpolar = burial(pos[:n], lz, lf, pos[n:], z[n:]) if pocket_burial else burial(lp, lz, lf, pp, pz)
    linked = torch.cdist(lp, lp) < 2.5
    linked.fill_diagonal_(False)
    order = torch.zeros((n, n), dtype=torch.long)
    for i, j, bond in bonds:
        linked[i, j] = linked[j, i] = True
        order[i, j] = order[j, i] = bond
    source, target = linked.nonzero(as_tuple=True)
    packed = torch.cdist(pocket, pocket) < 4.5
    packed.fill_diagonal_(False)
    contact_source, contact_target = (torch.cdist(lp, pocket) < 5.0).nonzero(as_tuple=True)
    node_type = torch.cat((torch.full((n,), LIGAND), kind[keep]))
    zeros = torch.zeros(len(pocket))
    return Data(pdb_id=name, z=z, pos=pos, ligand=node_type == LIGAND, node_type=node_type,
                aa=torch.cat((torch.zeros(n, dtype=torch.long), aa[keep])),
                residue_id=torch.cat((torch.full((n,), -1), residue[keep])), atom_features=torch.cat((lf, pf[keep])),
                buried_polar=torch.cat((polar, zeros)), buried_nonpolar=torch.cat((nonpolar, zeros)),
                ligand_descriptors=ligand_descriptors[None], ligand_edge_index=torch.stack((source, target)),
                ligand_bond_type=order[source, target],
                protein_edge_index=torch.stack(packed.nonzero(as_tuple=True)) + n,
                contact_edge_index=torch.stack((contact_source, contact_target + n)), y=torch.tensor([float(y)]))
