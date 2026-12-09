# Evaluation

Run commands from the repository root. Install the simulation environment first.

## Datasets and protocol

Obtain Matterport3D scenes after accepting their terms at <https://niessner.github.io/Matterport/>. Obtain R2R-CE v1-3 and RxR-CE from <https://jacobkrantz.github.io/vlnce/data>. This repository does not redistribute scene images or meshes.

Place scenes under `data/scene_datasets/mp3d/<scene>/<scene>.glb`, or configure the scene directory in the simulation task YAML. Prepare evaluation episodes from the extracted upstream `val_unseen` folders as described in [data](data.md):

```bash
python scripts/prepare_evaluation.py r2r --source <r2r-v1-3>/val_unseen
python scripts/prepare_evaluation.py rxr --source <rxr>/val_unseen
```

OpenNav-100 is the commonly used 100-episode file; [data](data.md) shows where to download it.

| Evaluation set | Episodes | Configuration | Episode list |
| --- | --- | --- | --- |
| R2R-CE val-unseen, full | 1,839 | `configs/r2r.yaml` | none |
| OpenNav-100 | 100 | `configs/r2r.yaml` + `configs/opennav100.yaml` | none |
| RxR-CE English-1,000 | 1,000 | `configs/rxr.yaml` | `configs/episodes/rxr_en1000.txt` |
| RxR-CE 100-episode subset (Uni-LaViRA's) | 100 | `configs/rxr.yaml` | `configs/episodes/rxr_subset100.txt` |

| Setting | R2R-CE | RxR-CE |
| --- | --- | --- |
| Language/role | English | English (`en-US`, `en-IN`), guide |
| Step budget | 500 | 500 |
| Sliding / agent radius | enabled / 0.10 m | enabled / 0.10 m |
| Forward / rotation | 0.25 m / 30 degrees | 0.25 m / 30 degrees |
| Success distance | 3 m | 3 m |

English-1,000 was sampled proportionally within scene × English locale × reference-path-length tercile strata (seed 20261017), excluding the 100-episode subset. The tercile boundaries are about 9.83 m and 17.50 m, giving 334 short, 332 medium, and 334 long routes.

## Configure services

Start the S1 service as described in [inference](inference.md), using the base model and the LoopVLN adapter. Set `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `LOOPVLN_S1_BASE_URL`. Secrets are supplied through environment variables; leave YAML free of credentials.

Replace `system2.model: YOUR_S2_MODEL_ID` in the selected method YAML with your own vision model ID, and configure the supported request parameters using the [API template](inference.md#connect-the-navigation-application).

## Observations

The agent receives the instruction, RGB-D observations, and the relative pose reported by Habitat's pose sensor. System 1 sees RGB only. BACKTRACK and the fallback move toward open floor plan over a local traversability map built from depth and collisions. Annotated goals, reference paths, and geodesic distances are used only for metrics and logs.

## Run and resume

```bash
python -m loopvln run --config configs/r2r.yaml --config configs/opennav100.yaml --limit 1

python -m loopvln run --config configs/r2r.yaml

python -m loopvln run --config configs/rxr.yaml \
  --episodes-file configs/episodes/rxr_en1000.txt

python -m loopvln inspect <run-directory>
python -m loopvln resume <run-directory> --config configs/rxr.yaml
```

Without `--episodes-file`, `run` evaluates every episode of `environment.data_path`. Resume with the same configuration and environment variables; completed episodes are skipped, and a changed configuration is rejected.

The main configs use one worker and GPU 0. Set `runtime.simulator_gpu_ids`, `runtime.workers`, and the S1 endpoint for your machine. `configs/reference_resources.yaml` records 16 workers over eight simulation GPUs and S1 ports 8000–8007 for the reference throughput setting; apply it as a second `--config` only when those resources and all S1 services are available. An endpoint containing `{port}` or `{gpu}` explicitly selects per-GPU routing; an ordinary URL always addresses that one service. Unset `LOOPVLN_S1_BASE_URL` to use the YAML template, or set it to the matching template.

## Inspect trajectories

```bash
python -m loopvln serve <run-directory> --host 127.0.0.1
```

Habitat rendering requires the matching datasets. With `--no-replay`, the viewer uses logged observations and metadata.
