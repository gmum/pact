import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

import paths
from baselines import ledgers
from baselines.linker.data import ROOT


@torch.no_grad()
def predictions(work, batch_size, device):
    """{pdb_id: (pK, predicted pK)} over the test split. A prediction depends on its batch-mates, so on batch_size."""
    os.chdir(work)
    sys.path.insert(0, ".")
    from dataloader.dataloader import BindingAffinityPrediction_Dataset, collate_fn_binding_affinity
    from model.modules import Bidirectional_Interaction_Type_Attention

    model = Bidirectional_Interaction_Type_Attention(emb_dim=960, num_types=7, hidden=512, nonneg=True,
                                                     use_sigmoid=False)
    model.load_state_dict(torch.load("checkpoints/best_predictor.pt", map_location=device))
    model = model.to(device).eval()
    out = {}
    loader = DataLoader(BindingAffinityPrediction_Dataset("evaluation/extracted_features", "test"),
                        batch_size=batch_size, shuffle=False, collate_fn=collate_fn_binding_affinity)
    for batch in loader:
        y_hat, _ = model(*(batch[k].float().to(device)
                           for k in ("ligand_ctx", "prot_tensors", "logits", "fg_mask", "prot_mask")))
        out.update(zip(batch["protein_names"], zip(batch["values"].reshape(-1).tolist(), y_hat.reshape(-1).tolist())))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--work", help="default: $PACT_WORK/linker_seed<seed>")
    parser.add_argument("--out", help="default: $PACT_WORK/ledgers/seed<seed>")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    work = Path(args.work or ROOT.parent / f"linker_seed{args.seed}").resolve()
    out = Path(args.out or paths.WORK / "ledgers" / f"seed{args.seed}").resolve()
    rows = [pd.DataFrame([(p, y, y_hat) for p, (y, y_hat) in predictions(work, size, device).items()],
                         columns=["pdb_id", "y", "y_hat"]).assign(set=name)
            for name, size in (("batch_one", 1), ("batch_sixteen", 16))]
    ledgers.write(pd.concat(rows).assign(seed=args.seed), "linker", "predictions", out)
