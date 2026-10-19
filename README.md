# PACT

Repo for paper "PACT: A Self-Explaining Scoring Function for Protein-Ligand Binding Affinity with Context-Dependent Interaction Terms".

## Quickstart

Needs conda ([Miniforge](https://github.com/conda-forge/miniforge)) and PDBbind v2020 with CASF-2016
([Inputs](#inputs)). From a clone of this repository:

```bash
conda env create -f environment.yml && conda activate pact   # CPU PyTorch
sh fetch_sources.sh        # public sources (120 MB) to ../pact-sources
export PDBBIND=... CASF=...
python run.py build        # the data (3.4 GiB) to ../pact-data; 7-25 min
python run.py reproduce    # every number, on the CPU, to out/shipped/<part>.json; 5-7 min
```

`reproduce` recomputes the paper's results from the shipped checkpoints. Run part of it with `--only`, for example `python run.py reproduce --only accuracy rigid`.

## Inputs

PDBbind v2020 and CASF-2016 come from PDBbind after registration. `$PDBBIND` holds one folder per complex (the refined set plus the general set's other protein-ligand complexes); `$CASF` holds CASF-2016's core set and docking decoys:

```bash
tar xzf PDBbind_v2020_refined.tar.gz && tar xzf PDBbind_v2020_other_PL.tar.gz
mkdir pdbbind && mv refined-set/???? v2020-other-PL/???? pdbbind/
tar xzf CASF-2016.tar.gz CASF-2016/coreset CASF-2016/decoys_docking
export PDBBIND=$PWD/pdbbind CASF=$PWD/CASF-2016
```

`fetch_sources.sh` downloads the rest to `$PACT_SOURCES` (default `../pact-sources`): the table and external sets
(BDB2020+, EGFR, Mpro) of [LP-PDBbind](https://github.com/THGLab/LP-PDBBind), the CleanSplit splits from
[GEMS](https://github.com/camlab-ethz/GEMS), and the 3D-MMP set of Kalinowsky et al. (ACS Omega 2018).

Disk: about 18 GB (PDBbind 10 GB, the data 3.4 GiB, conda 3.4 GB), 4 GB more with the CUDA build.

## Retraining

Needs a CUDA GPU and the CUDA build of the same PyTorch:

```bash
pip install torch==2.12.1+cu130 --index-url https://download.pytorch.org/whl/cu130
python run.py train                              # the 6 LP seeds; 25 min on one RTX A4000
python run.py train --cleansplit                 # optional: the 5 CleanSplit folds; 81 min
python run.py reproduce --checkpoints retrained  # to out/retrained/
```

Other GPUs or library versions can change the low decimals.

## Data and licences

No structures are shipped; `build` makes everything from the sources, which keep their own licences, as does the baselines' upstream code.

## Baselines (optional)

Each baseline runs with its authors' code (pinned in `baselines/upstream.tsv`) through an adapter with `data.py`,
`train.py` and `explain.py`:

```bash
sh baselines/fetch.sh     # upstream code (0.8 GB) to baselines/upstream/
export PACT_WORK=...      # inputs, checkpoints and outputs; PDBBIND and the sources as for build
python -m baselines.gign.data --split train val test
python -m baselines.gign.train --model GIGN --seed 0
python -m baselines.gign.explain --model GIGN --seed 0 --checkpoint $PACT_WORK/gign/GIGN_seed0.pt
# likewise for each model
```

| model | upstream | adapter | environments (`baselines/envs/`) |
|---|---|---|---|
| RF-Score, SchNet, EGNN, GIGN | [GIGN](https://github.com/guaguabujianle/GIGN) | `rfscore/`, `gign/` | `baselines` |
| IGN | GIGN | `ign/` (run `ign.mols` first) | `baselines`, `ign` |
| PIGNet2 | [PIGNet2](https://github.com/mseok/PIGNet2) | `pignet2/` | `pignet2` |
| CheapNet | [CheapNet](https://github.com/hyukjunlim/CheapNet) | `cheapnet/` (run `cheapnet.complexes` first) | `structures`, `baselines` |
| CENsible | [CENsible](https://github.com/durrantlab/censible), [gnina/scripts](https://github.com/gnina/scripts) | `censible/` | `baselines`, `censible`, `censible-tools` |
| LINKER | [LINKER](https://github.com/HySonLab/LINKER) | `linker/` | `linker` |
| GRIPHIN | [GRIPHIN](https://github.com/molinfo-vienna/GRIPHIN) | none: upstream's configuration and checkpoint | |

CENsible also needs a GPU; LINKER needs the authors' preprocessed data (Zenodo 18323765) in `$LINKER_DATA` and the
ESM-C 300M weights.

PIGNet2 needs three edits in `baselines/upstream/PIGNet2` to run with the `pignet2` environment (redo them if you
rerun `fetch.sh`, which resets the code):
- `dataset/preprocess/generate_data.py`: move `from protonate import protonate_ligand, protonate_pdb` from the top of
  the file into the start of `main()`.
- `src/data/data.py`, in `complex_to_data`: change `ligand.keys` and `target.keys` to `ligand.keys()` and
  `target.keys()`.
- `src/models/pignet.py` and `src/models/pignet_morse.py`: change `from torch_scatter import scatter` to
  `from torch_geometric.utils import scatter`, and add `dim=1` to the `scatter(energies_pairs, ...)` call.
