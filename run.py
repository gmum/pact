import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import paths

LP = [f"lp{i}" for i in range(6)]
CLEANSPLIT = [f"cleansplit{i}" for i in range(5)]


def used(kind):
    """The checkpoints reproduce reads; retrained CleanSplit folds count only when all five are there."""
    folder = paths.ROOT / "checkpoints" / kind
    if kind == "shipped" or all((folder / f"{name}.pt").is_file() for name in CLEANSPLIT):
        return LP + CLEANSPLIT
    return LP


def reproduce(args):
    if not (paths.DATA / "prolif/residue_map.json").is_file():
        sys.exit(f"no finished build in {paths.DATA} (its last file is prolif/residue_map.json); run run.py build")
    missing = [n for n in used(args.checkpoints) if not (paths.CHECKPOINTS / f"{n}.pt").is_file()]
    if missing:
        sys.exit(f"missing {len(missing)} checkpoint(s) in {paths.CHECKPOINTS}: {', '.join(missing)}; run run.py train")
    from pact.paper import PORTS

    chosen = args.only or list(PORTS)
    unknown = sorted(set(chosen) - set(PORTS))
    if unknown:
        sys.exit(f"unknown part(s) {unknown}; choose from {list(PORTS)}")
    out = paths.OUT / args.checkpoints
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    for part in chosen:
        began = time.time()
        try:
            result = PORTS[part]()
        except Exception:
            traceback.print_exc()
            result = {"error": traceback.format_exc(limit=1)}
            failed.append(part)
        (out / f"{part}.json").write_text(json.dumps(result, indent=1, default=lambda x: x.item()))
        print(f"{part}: {time.time() - began:.0f}s -> {out / f'{part}.json'}", flush=True)
    if failed:
        sys.exit(f"failed: {', '.join(failed)}")


def train(args):
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    import torch

    if not torch.cuda.is_available():
        sys.exit("run.py train requires a CUDA GPU (none is visible)")
    from pact.train import train as train_one

    datasets = [name for name in ("lp", "cleansplit") if getattr(args, name)] or ["lp"]
    jobs = [(name, i) for name in datasets for i in (args.seeds or range(6 if name == "lp" else 5))]
    folder = Path(args.out) if args.out else None
    with ProcessPoolExecutor(len(jobs), mp_context=get_context("spawn")) as pool:
        for path in pool.map(partial(train_one, epochs=args.epochs, folder=folder), *zip(*jobs)):
            print("saved", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PACT paper supplement")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="build the data from PDBbind, CASF-2016 and the public sources (CPU)")
    command = commands.add_parser("reproduce", help="recompute every paper number (CPU)")
    command.add_argument("--checkpoints", choices=("shipped", "retrained"), default="shipped")
    command.add_argument("--only", nargs="+", metavar="PART")
    command = commands.add_parser("train", help="retrain PACT (one CUDA GPU)")
    command.add_argument("--lp", action="store_true", help="LP-PDBbind, seeds 0-5 (the default)")
    command.add_argument("--cleansplit", action="store_true", help="CleanSplit, folds 0-4; heavy, so only on request")
    command.add_argument("--seeds", type=int, nargs="+")
    command.add_argument("--epochs", type=int, default=400)
    command.add_argument("--out")
    args = parser.parse_args()
    if args.command == "reproduce":
        paths.CHECKPOINTS = paths.ROOT / "checkpoints" / args.checkpoints
        reproduce(args)
    elif args.command == "train":
        train(args)
    else:
        from pact.build import build

        build()
