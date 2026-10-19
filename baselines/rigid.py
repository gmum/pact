import math

import torch

AMPLITUDES = (0.10, 0.25)


def translations(pdb_ids):
    """Three unit directions per complex, drawn from one stream in the order given."""
    generator = torch.Generator().manual_seed(1906)
    out = {}
    for pdb_id in pdb_ids:
        directions = torch.randn(3, 3, generator=generator)
        out[pdb_id] = directions / directions.norm(dim=1, keepdim=True)
    return out


def rotation_stream(pdb_id, rms):
    seed = 20260916 + int.from_bytes(pdb_id.encode(), "little") % 10_000_000 + (0 if rms == 0.10 else 7)
    return torch.Generator().manual_seed(seed)


def rotate_and_translate(pos, ligand, rms, generator):
    """Move the ligand by `rms` A RMS: a rotation about its centroid using half the budget, then a translation."""
    centre = pos[ligand].mean(0)
    centred = pos[ligand] - centre
    axis = torch.randn(3, generator=generator, dtype=pos.dtype)
    axis = axis / axis.norm()
    lever = float((centred - (centred @ axis)[:, None] * axis).square().sum(1).mean().sqrt())
    angle = 2.0 * math.asin(min(rms * math.sqrt(0.5) / (2.0 * lever), 1.0))
    k = torch.tensor([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]], dtype=pos.dtype)
    rotated = centred @ (torch.eye(3, dtype=pos.dtype) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)).T
    achieved = float((rotated - centred).square().sum(1).mean().sqrt())
    step = torch.randn(3, generator=generator, dtype=pos.dtype)
    moved = pos.clone()
    moved[ligand] = rotated + centre + step / step.norm() * math.sqrt(max(rms**2 - achieved**2, 0.0))
    return moved
