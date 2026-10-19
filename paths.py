import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("PACT_DATA", ROOT.parent / "pact-data")).resolve()
CHECKPOINTS = ROOT / "checkpoints" / "shipped"
OUT = ROOT / "out"

PDBBIND = Path(os.environ.get("PDBBIND", ROOT.parent / "pdbbind")).resolve()
CASF = Path(os.environ.get("CASF", ROOT.parent / "CASF-2016")).resolve()
SOURCES = Path(os.environ.get("PACT_SOURCES", ROOT.parent / "pact-sources")).resolve()
WORK = Path(os.environ.get("PACT_WORK", ROOT.parent / "pact-work")).resolve()
UPSTREAM = ROOT / "baselines" / "upstream"


def need(name):
    path = DATA / name
    if not path.exists():
        raise FileNotFoundError(f"missing data file: {name}; run run.py build")
    return path
