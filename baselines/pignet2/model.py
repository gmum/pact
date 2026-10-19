import sys

import torch
from omegaconf import OmegaConf

import paths

sys.path.insert(0, str(paths.UPSTREAM / "PIGNet2/src"))
from models import physics
from models.pignet import PIGNet

KCAL_PER_PK = 1.3642470130342386
CHANNELS = ("vdw", "hbond", "metal", "hydrophobic")


def build(config, in_features):
    return PIGNet(OmegaConf.create({
        "run": {k: config.run[k] for k in ("dropout_rate", "lr", "weight_decay", "loss_dvdw_ratio")},
        "model": OmegaConf.to_container(config.model, resolve=True),
        "data": {"scoring": {"objective": "regression", "loss_ratio": 1.0}},
    }), in_features)


def load(checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = build(OmegaConf.create(saved["config"]), saved["in_features"])
    model.load_state_dict(saved["model_state_dict"])
    return model.eval()


@torch.no_grad()
def pairs(model, sample):
    """(ligand node, protein node) pairs, their distances, each pair's energy per channel (kcal/mol) and the rotor
    penalty that divides it: PIGNet.forward up to its sum over pairs."""
    config = model.config.model
    x = model.conv(model.embed(sample.x), sample.edge_index, sample.edge_index_c)
    index = physics.interaction_edges(sample.is_ligand, sample.batch)
    distance = physics.distances(sample.pos, index)
    keep = (config.interaction_range[0] <= distance) & (distance <= config.interaction_range[1])
    index, distance = index[:, keep], distance[keep]
    both = torch.cat((x[index[0]], x[index[1]]), -1)
    radii = (sample.vdw_radii[index[0]] + sample.vdw_radii[index[1]]
             + model.nn_dvdw(both).view(-1) * config.dev_vdw_radii_coeff)
    epsilon = (model.nn_vdw_epsilon(both).view(-1) * (config.vdw_epsilon_scale[1] - config.vdw_epsilon_scale[0])
               + config.vdw_epsilon_scale[0])
    energy = torch.stack([
        physics.lennard_jones_potential(distance, radii, epsilon, config.vdw_N_short, config.vdw_N_long),
        physics.linear_potential(distance, radii, -(model.hbond_coeff ** 2), *config.hydrogen_bond_cutoffs),
        physics.linear_potential(distance, radii, -(model.hbond_coeff ** 2), *config.metal_ligand_cutoffs),
        physics.linear_potential(distance, radii, -(model.hydrophobic_coeff ** 2), *config.hydrophobic_cutoffs),
    ]) * physics.interaction_masks(sample.is_metal, sample.is_h_donor, sample.is_h_acceptor, sample.is_hydrophobic,
                                   index)
    penalty = (1 + model.rotor_coeff ** 2 * sample.rotor.view(-1)[sample.batch[index[0]]]
               if config.rotor_penalty else 1.0)
    return index, distance, energy, penalty
