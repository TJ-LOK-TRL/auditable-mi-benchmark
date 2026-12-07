# legacy_engines

41 of the 2600 deep-learning entries in `data/predictions.npz` (13 models, 20 datasets, 10 seeds)
were trained with earlier versions of the engine. Five models (EEGNet, ShallowConvNet, EEGEncoder,
SincNet and EEG-TCNet) were later rewritten for speed. The rewrites compute the same function but
not always the same float32 result, so the later engine does not reproduce these entries bit for
bit. Five of the 41 runs were also interrupted and resumed from a checkpoint.

This folder holds the engine versions and the configurations that reproduce the 41 entries. Each
reproduction was compared with the stored predictions, and all 41 are identical for every test trial
of every subject. All other deep entries and all classical entries come from the main engine
version of the benchmark, which `../training/` holds.

## Contents

| Path | What it is |
|---|---|
| `entries.csv` | The 41 entries (dataset, model, seed, accuracy) and how each one is reproduced |
| `engines/engine_<commit>.tar.gz` | The engine at that commit, library code only (`src/`, `scripts/benchmark.py` and the CUDA graph registry when the commit has one) |
| `configs/<name>.yaml` | Run configurations, with the dataset and model settings of the original runs |
| `run.sh` | Runs one configuration with one engine version |
| `run_stop.py` | Phase 1 of a resumed entry (see below) |
| `requirements.txt` | Package versions of the environment that produced and reproduced the results |

## Environment

Python 3.10, torch 2.5.1 with CUDA 12.1 and the packages in `requirements.txt`. The original runs
and the reproductions ran on an NVIDIA A100-PCIE-40GB. Results on another GPU or with other library
versions may differ in the last bits and then in some predictions. MOABB downloads the EEG data into
`MNE_DATA` on first use.

## Fresh entries (36)

```bash
./run.sh <engine> <config>
```

with the `engine` and `config` columns of `entries.csv`. A configuration trains several entries in
one process, in the order of the original run. Run it whole, because the random state is set once
per model and dataset and then carries over subjects and folds. The entries are written to
`work/out/<config>/.cache/`, one JSON file per entry with the predictions of every subject.

## Resumed entries (5)

The original process was stopped during training and a restart resumed from the checkpoints it had
saved. Before 27 October 2026 the engine resumed every fold that had a checkpoint, restored the model,
optimizer and gradient scaler, and did not restore the random state or the early stopping counters.
The result is deterministic but depends on where the first process stopped. Two phases reproduce it.

```bash
./run.sh <phase1_engine> <phase1_config> <stop_fit> <stop_epoch>
./run.sh <engine> <config>
```

Phase 1 runs the engine of the stopped process and ends it right after the checkpoint of epoch
`stop_epoch` in fit `stop_fit` (fits counted from 1 in that process), which is where the original
restart resumed from. Phase 2 runs the engine of the restart, which resumes from the checkpoints
phase 1 left.

## Checkpoints

These engines save a checkpoint every 20 epochs, keep it, and resume from any checkpoint they find.
`run.sh` therefore refuses to start a configuration whose checkpoint folder already exists, except
phase 2, which needs the folder of phase 1. To repeat a run, set `LEGACY_WORK` to a new folder.

## Running time

The reproduction of all 41 entries took about 16 hours on one A100 with up to 12 runs sharing the
GPU. The longest configurations are those with PhysionetMI (109 subjects) and Schirrmeister2017.

## Tests

Each archive was extracted on its own and used to retrain subject 1 of one of its entries. All
predictions were identical to the stored ones, or, for the engines used only in a resumed entry, to
the unpacked engine used for the full reproduction. Running `run.sh` in both phases for
BNCIHorizon2014002 EEG-TCNet seed 50 reproduced all 2240 predictions of that entry.
