# training

The engine and the configurations that trained the pipelines of the benchmark. Together with
`../legacy_engines/` they produce every entry in `data/predictions.npz`.

- `configs/neural.yaml` trains the 13 deep models on the 20 datasets with seeds 42 to 51
  (2600 entries).
- `configs/classical.yaml` trains the 16 classical pipelines on the 20 datasets (320 entries).
- 41 of the deep entries were trained with earlier engine versions. `../legacy_engines/` reproduces
  them, and its `entries.csv` lists them.

## Contents

| Path | What it is |
|---|---|
| `engine_161396c.tar.gz` | The engine at commit 161396c with the two patches below, library code only (`src/`, `scripts/benchmark.py` and the CUDA graph registry) |
| `patches/entropy_bands.patch` | Lets EntropyEncoder take its frequency bands as a parameter, as the run of the band pipelines did |
| `patches/search_split_folds.patch` | Adds the `Folds` search split and the `cv` key of classical pipelines in the YAML |
| `configs/` | The two run configurations, with the dataset and model settings of the original runs |
| `run.sh` | Runs one configuration |
| `requirements.txt` | Package versions of the environment that produced and reproduced the results |

## Running

```bash
./run.sh neural --dataset BCICompIV2a --model EEGNet
./run.sh classical --dataset BCICompIV2a
```

The options after the configuration name are those of the engine's `scripts/benchmark.py`
(`--dataset`, `--model`, `--exclude-dataset`, `--exclude-model`), with the dataset and pipeline
names of `data/predictions.npz`. To train only some seeds, edit
the `seeds` list in `configs/neural.yaml`. The entries are written to
`work/out/<configuration>/.cache/`, one JSON file per dataset, pipeline and seed with the
predictions of every subject. Finished entries are skipped when the command is run again.

The random state is set at the start of each dataset, pipeline and seed and then carries over
subjects and folds, so an entry is only reproduced when all its subjects are trained in order.

## Two details of the classical pipelines

The grid search of each classical pipeline scores its candidates by 5-fold cross-validation inside
the training data. Nine pipelines were run when these inner folds were plain consecutive blocks,
and the seven band pipelines were run later with stratified folds. The configuration sets
`cv: {Folds: {n_splits: 5}}` on the nine, and the seven use the default stratified folds.

The two XGBoost pipelines need a visible GPU. Each joblib worker then opens a CUDA context, so limit
the number of workers, for example with `LOKY_MAX_CPU_COUNT=8` on a 40 GB A100.

## Environment

Python 3.10, torch 2.5.1 with CUDA 12.1 and the packages in `requirements.txt`. The original runs
and the reproductions ran on an NVIDIA A100-PCIE-40GB. Results on another GPU or with other library
versions may differ in the last bits and then in some predictions. MOABB downloads the EEG data into
`MNE_DATA` on first use.

The deep models ran with checkpoints, and this engine does not restore every state when it resumes
from one. The configuration therefore has no checkpoints, and a run that is interrupted starts its
current entry again from the beginning.

## Tests

A dry run expanded both configurations with this engine and computed the cache key of every entry
without training. For all 2600 deep and all 320 classical entries, the data, the evaluation
protocol and the model settings are those stored with the entry. Nine classical pipelines stored
their model settings in the format of an earlier engine version, and for them the settings were
compared one by one.

The archive was then extracted on its own and used to retrain subject 1, which is trained first and
can therefore be reproduced alone, of 52 deep entries (the 13 models on BNCIHorizon2014002 with
seeds 44 and 51, on Cho2017 with seed 46 and on Zhou2016MI with seed 45) and of 64 classical entries
(the 16 pipelines on BNCIHorizon2014002, Cho2017, Weibo2014 and Kaya2018). All predictions were
identical to the stored ones.
