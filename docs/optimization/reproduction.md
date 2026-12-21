# Reproducing the MFGCS paper

This page reruns the experiments of *Revisiting Multi-Object Tracking Baselines: Hyperparameter
Optimization with Multi-Fidelity Greedy Coordinate Search*
([arXiv:2609.12261](https://arxiv.org/abs/2609.12261)). It covers the main validation results for
four trackers on DanceTrack and SportsMOT, the optimizer ablations on SORT and DanceTrack, the
report figures, and the test-split submissions. The method and the results are described in
[report.md](report.md).

## What each step produces

| Step | Produces | Paper |
|---|---|---|
| [1. Setup](#1-setup) | Container, datasets, detector checkpoints | - |
| [2. Detection cache](#2-detection-cache) | Cached YOLOX-X detections per dataset | Appendix, object detection |
| [3. Main results](#3-main-results) | TPE and MFGCS on 4 trackers × 2 datasets, and the committed tuned configs | Main validation table, appendix tables of optimized hyperparameters |
| [4. Manual baselines](#4-manual-baselines) | Score of each hand-tuned configuration | "Manual" column |
| [5. Ablations](#5-ablations) | Random, TPE, GP-BO, Hyperband and MFGCS variants on SORT and DanceTrack | Ablation tables and figures |
| [6. Reports and figures](#6-reports-and-figures) | Markdown reports and running-best HOTA charts | Figures 2, 4, 5 |
| [7. Test split](#7-test-split) | Tracker outputs to submit to the evaluation servers | Test-split table |

## Requirements

The experiments ran on one machine with an Intel Core i7-12700K CPU and an NVIDIA GeForce RTX 3070
GPU (8 GB, CUDA 12.1). The detector needs the GPU. It runs once per dataset and split to fill the
detection cache, and every optimization trial afterwards reads cached detections.

With a warm cache, one full pass over DanceTrack-val (25 scenes) takes two to three minutes, so a
100-trial TPE, Random or GP-BO study on SORT and DanceTrack takes about 258 minutes.
[report.md](report.md) lists the cost of every study.

## 1. Setup

The configs use absolute paths that match the Docker container in `docker/`: the code is mounted at
`/motrack` and the data directory at `/media/home`. Running inside the container needs no path
changes.

1. Clone the repository.

   ```bash
   git clone https://github.com/Robotmurlock/Motrack.git
   cd Motrack
   ```

2. Create `.env` from the example and set `DATA` to the host directory that holds the datasets
   and checkpoints, and `GPU` to the GPU index.

   ```bash
   cp .env.example .env
   ```

3. Download the datasets into `DATA`, keeping the MOT Challenge layout
   (`<split>/<scene>/img1/`, `gt/gt.txt`, `seqinfo.ini`). The test splits ship without `gt/`.

   | Dataset | Source | Path under `DATA` |
   |---|---|---|
   | DanceTrack | [github.com/DanceTrack/DanceTrack](https://github.com/DanceTrack/DanceTrack) | `DanceTrack-orig/{train,val,test}/` |
   | SportsMOT | [github.com/MCG-NJU/SportsMOT](https://github.com/MCG-NJU/SportsMOT) | `SportsMOT/sportsmot_publish/dataset/{train,val,test}/` |

4. Place the frozen YOLOX-X checkpoints and the class lookup files at the paths the detector
   configs expect.

   | Dataset | Checkpoint | Lookup file |
   |---|---|---|
   | DanceTrack | `DanceTrack-orig/.other/bytetrack_models/bytetrack_model.pth.tar` | `DanceTrack-orig/.other/.lookup.json` |
   | SportsMOT | `models/detection/sportsmot.pth.tar` | `models/detection/sportsmot.lookup.json` |

   <!-- TODO(author): add the download link of each checkpoint. The DanceTrack config cites the
   ByteTrack repository (ByteTrack_ablation); the paper says the SportsMOT checkpoint is the one
   released with the dataset. -->

   Both detectors predict a single class (`_num_classes = 1` in
   `configs/od/mmdet/yolox_x_bytetrack.py`), so the lookup file only names it. Detection labels are
   used only in tracker matching, where equal labels always match, so any single-class mapping gives
   the same tracking results:

   ```json
   {"token_to_index": {"pedestrian": 0}, "unknown_token": "<unk>", "add_unknown_token": false}
   ```

5. Build and start the container, then open a shell in it. The compose file attaches to an
   external network named `motrack-net`.

   ```bash
   docker network create motrack-net
   docker compose -f docker/docker-compose.yaml --env-file .env up -d --build motrack-env
   docker exec -it motrack-env bash
   ```

   Run every command below from `/motrack` inside the container.

## Command conventions

All runs are Hydra commands. Three flags recur:

- `mlflow.enabled=false` turns off MLflow logging. Results go to disk either way. Leave it out if
  the MLflow stack from `docker/mlflow-stack.compose.yaml` is running.
- `--config-path /motrack/configs/trackers/sportsmot` selects the SportsMOT configs. The CLIs
  default to the DanceTrack configs.
- `++optimizer.sampler_params.seed=42` fixes the seed of the TPE sampler, which the TPE configs
  leave unset. The MFGCS and GP-BO configs already set seed `42`.

Each run writes to `/media/home/motrack-outputs/<dataset>/<experiment>/val/`. The optimizer
refuses to start if the study directory already exists, so delete the directory of a failed run
before you rerun it.

## 2. Detection cache

Detections are computed once per dataset and cached, so every trial reads identical detections.
The detector writes a cache entry for every frame it processes, so the first optimization run on a
dataset fills the cache: MFGCS runs one full pass before its search starts, and TPE fills it during
its first trial. The pass takes about 1.5 hours on DanceTrack-val. Later runs on the same dataset
reuse the cache.

The cache paths (`object_detection.cache_path`) point to `/workspace/motrack/...`, which is inside
the container and not on a volume. The cache survives container restarts but not container
removal. To keep it on the host, add an override such as
`object_detection.cache_path=/media/home/cache/dancetrack_mmdet_yolox_low_conf` to every command.
The cache path is not part of the run hash, so this override does not change any output directory.

## 3. Main results

The main table compares TPE (100 trials) with MFGCS (`g5r3-n6-s6`: grid 5, 3 rounds, 6-scene
subsets, at most 6 sweeps) on every tracker and dataset.

DanceTrack:

```bash
for t in sort bytetrack sparsetrack movesort; do
  python -m motrack.cli.optimize --config-name optimization/tpe_$t \
    mlflow.enabled=false ++optimizer.sampler_params.seed=42
done

for t in bytetrack sparsetrack movesort; do
  python -m motrack.cli.optimize --config-name optimization/mfgcs_$t mlflow.enabled=false
done

# The committed mfgcs_sort config uses 3-scene subsets; the paper's SORT run uses 6.
python -m motrack.cli.optimize --config-name optimization/mfgcs_sort mlflow.enabled=false \
  experiment=sort-mfgcs-g5r3-n6-s6 optimizer.study_name=dancetrack_sort_mfgcs_g5r3_n6_s6 \
  optimizer.sampler_params.scene_sampler.params.n=6
```

SportsMOT:

```bash
for t in sort bytetrack sparsetrack movesort; do
  python -m motrack.cli.optimize --config-path /motrack/configs/trackers/sportsmot \
    --config-name optimization/tpe_$t mlflow.enabled=false ++optimizer.sampler_params.seed=42
  python -m motrack.cli.optimize --config-path /motrack/configs/trackers/sportsmot \
    --config-name optimization/mfgcs_$t mlflow.enabled=false
done
```

The SportsMOT directory also holds `*_v2` and `*_n10` configs, with other search spaces and subset
sizes. The paper does not use them.

Each study writes its best trial to
`/media/home/motrack-outputs/<dataset>/<experiment>/val/optimizations/<study_name>/optimization_results.json`.
The `best_trial.value` field is the validation HOTA in the main table.

### Tuned configurations

The 16 best configurations from the paper's appendix tables of optimized hyperparameters are
committed, so they can be evaluated without rerunning the studies. Each one is the best trial of its
study applied to the hand-tuned tracker config:

| File | Content |
|---|---|
| `configs/trackers/<dataset>/algorithm/<tracker>_<optimizer>.yaml` | Tracker hyperparameters |
| `configs/trackers/<dataset>/<tracker>_<optimizer>.yaml` | Run config with the detector, postprocessing and evaluation settings of the optimization run |

`<tracker>` is `sort`, `movesort`, `bytetrack` or `sparsetrack`, and `<optimizer>` is `tpe` or
`mfgcs`. The header of each file names the study, the best trial and its validation HOTA. To score
one on the validation split:

```bash
python -m motrack.cli.inference --config-name sparsetrack_mfgcs mlflow.enabled=false
python -m motrack.cli.eval --config-name sparsetrack_mfgcs mlflow.enabled=false
```

## 4. Manual baselines

The hand-tuned configurations are the tracker configs `configs/trackers/<dataset>/algorithm/<tracker>.yaml`.
They are also the starting point of every MFGCS run and of the warm-started samplers. To score one,
run inference and evaluation with the optimization config and no parameter overrides, so that the
detector, postprocessing and evaluation settings match the optimizer runs:

```bash
python -m motrack.cli.inference --config-name optimization/tpe_sort \
  mlflow.enabled=false experiment=sort-manual
python -m motrack.cli.eval --config-name optimization/tpe_sort \
  mlflow.enabled=false experiment=sort-manual
```

Replace `sort` with the tracker name, and add the SportsMOT `--config-path` for SportsMOT. The
HOTA is in `eval_results.json` in the run directory.

## 5. Ablations

The ablations run every optimizer family on the SORT search space on DanceTrack-val. The
experiment names below are the names the report configs in step 6 expect. `sort-tpe` and
`sort-mfgcs-g5r3-n6-s6` come from step 3.

Run each study as follows:

```bash
python -m motrack.cli.optimize --config-name optimization/<config> mlflow.enabled=false <overrides>
```

Studies with a committed config:

| Experiment | `<config>` | `<overrides>` |
|---|---|---|
| `sort-random` | `random_sort` | `'++optimizer.sampler_params={seed:42}'` |
| `sort-tpe-prior` | `tpe-prior_sort` | `++optimizer.sampler_params.seed=42` |
| `sort-tpe-gamma030` | `tpe_sort_gamma030` | `++optimizer.sampler_params.seed=42` |
| `sort-tpe-multivariate` | `tpe_sort_multivariate` | `++optimizer.sampler_params.seed=42` |
| `sort-tpe-neic64` | `tpe_sort_neic64` | `++optimizer.sampler_params.seed=42` |
| `sort-tpe-neic64-gamma010` | `tpe_sort_neic64_gamma010` | `++optimizer.sampler_params.seed=42` |
| `sort-gp` | `gp_sort` | none |

The remaining studies have no committed config. Their overrides follow from the experiment names
and the settings listed in [report.md](report.md), applied to the closest committed config. Each one
also needs `experiment=<experiment>` and a unique `optimizer.study_name`, for example
`optimizer.study_name=dancetrack_sort_bohb`. In the table, `N` stands for
`optimizer.sampler_params.scene_sampler.params.n` and `C.` for
`optimizer.sampler_params.coordinate_optimizer.params.`. Keep the single quotes around overrides
that contain braces, or the shell splits them at the commas:

| Experiment | `<config>` | Settings to override |
|---|---|---|
| `sort-gp-warmup20` | `gp_sort` | `optimizer.sampler_params.n_startup_trials=20` |
| `sort-gp-prior` | `gp_sort` | `optimizer.sampler=warm_gp` |
| `sort-bohb` | `tpe_sort` | `++optimizer.sampler_params.seed=42 '++optimizer.sampler_params.pruner={min_resource:3,max_resource:25,reduction_factor:3}'` |
| `sort-hyperband-random` | `random_sort` | `'++optimizer.sampler_params={seed:42,pruner:{min_resource:3,max_resource:25,reduction_factor:3}}'` |
| `sort-mfgcs-g5r3-n3-s6` | `mfgcs_sort` | none |
| `sort-mfgcs-g5r3-n9-s6` | `mfgcs_sort` | `N=9` |
| `sort-mfgcs-g4r2-n3-s6` | `mfgcs_sort` | `C.grid=4 C.rounds=2` |
| `sort-mfgcs-g5r2-n6-s6` | `mfgcs_sort` | `C.rounds=2 N=6` |
| `sort-mfgcs-g7r2-n6-s6` | `mfgcs_sort` | `C.grid=7 C.rounds=2 N=6` |
| `sort-mfgcs-g7r3-n6-s6` | `mfgcs_sort` | `C.grid=7 N=6` |
| `sort-gcs-no-mf-g5r3-n25-s6` | `mfgcs_sort` | `N=25` (every subset is the full split) |
| `sort-mfgcs-tern5-n3-s6` | `mfgcs_ternary_sort` | none |
| `sort-mfgcs-tern5-n6-s6` | `mfgcs_ternary_sort` | `N=6` |
| `sort-mfgcs-rand5-n3-s6` | `mfgcs_random_sort` | none |
| `sort-mfgcs-rand20-n6-s6` | `mfgcs_random_sort` | `C.n_candidates=20 N=6` |

For example, the full command for `sort-mfgcs-g7r2-n6-s6` is:

```bash
python -m motrack.cli.optimize --config-name optimization/mfgcs_sort mlflow.enabled=false \
  experiment=sort-mfgcs-g7r2-n6-s6 optimizer.study_name=dancetrack_sort_mfgcs_g7r2_n6_s6 \
  optimizer.sampler_params.coordinate_optimizer.params.grid=7 \
  optimizer.sampler_params.coordinate_optimizer.params.rounds=2 \
  optimizer.sampler_params.scene_sampler.params.n=6
```

The Hyperband rungs evaluate 3, 9 and 25 scenes. 25 is the size of DanceTrack-val, so the last rung
is a full evaluation.

## 6. Reports and figures

The report tool reads the optimization results from disk and writes a Markdown report and charts
to `/media/home/motrack-outputs/<dataset>/reports/val/`. Each report config groups studies by
experiment name.

| Report config | Dataset | Groups |
|---|---|---|
| `optimization/report_best_across_families` | DanceTrack | Best study of each optimizer family |
| `optimization/report_per_family` | DanceTrack | TPE, Random, MFGCS and GP-BO variants |
| `optimization/report_cross_tracker` | DanceTrack | TPE and MFGCS per tracker |
| `optimization/report_cross_tracker` | SportsMOT | TPE and MFGCS per tracker |

```bash
python -m tools.analysis.report_optimization --config-name optimization/report_best_across_families mlflow.enabled=false
python -m tools.analysis.report_optimization --config-name optimization/report_per_family mlflow.enabled=false
python -m tools.analysis.report_optimization --config-name optimization/report_cross_tracker mlflow.enabled=false
python -m tools.analysis.report_optimization --config-path /motrack/configs/trackers/sportsmot \
  --config-name optimization/report_cross_tracker mlflow.enabled=false
```

The running-best HOTA charts against cumulative scenes evaluated correspond to the paper's
Figures 2, 4 and 5.

<!-- TODO(author): the paper's Figure 3 (four-panel MFGCS ablation) and the grid-contraction
diagram are not produced by any script in this repository. -->

## 7. Test split

The test-split ground truth is withheld by the benchmark organizers, so the test scores come from
each benchmark's evaluation server. For each tracker and dataset, the paper runs the
[tuned configuration](#tuned-configurations) with the higher validation HOTA on the test split:

| Dataset | Configs |
|---|---|
| DanceTrack | `sort_mfgcs`, `bytetrack_tpe`, `sparsetrack_mfgcs`, `movesort_tpe` |
| SportsMOT | `sort_tpe`, `bytetrack_mfgcs`, `sparsetrack_tpe`, `movesort_mfgcs` |

SportsMOT ByteTrack reaches 78.85 with both optimizers. The paper uses the MFGCS configuration.

1. Run inference on the test split with the tuned run config:

   ```bash
   python -m motrack.cli.inference --config-name sparsetrack_mfgcs mlflow.enabled=false \
     inference.split=test
   ```

2. Submit the `.txt` files from `inference/<config_hash>/offline/` in the run directory under
   `/media/home/motrack-outputs/dancetrack/dancetrack-sparsetrack-mfgcs-tuned/test/`. The dataset
   pages above link to the evaluation servers.

To test the best trial of a study you reran, print its parameters as Hydra overrides and pass them
to inference with the study's optimization config, `experiment=<name>` and `inference.split=test`:

```bash
python -c "import json, sys; p = json.load(open(sys.argv[1]))['best_trial']['params']; print(' '.join(f'{k}={json.dumps(v)}' for k, v in p.items()))" \
  /media/home/motrack-outputs/dancetrack/sort-tpe/val/optimizations/dancetrack_sort_tpe/optimization_results.json
```

The first test-split run computes and caches the test detections, so it needs the GPU and takes
longer than the validation runs. `motrack.cli.eval` refuses the test split because it has no ground
truth.

← [Hyper-parameter optimization report](report.md)
