# Evaluation data

Simulation evaluation uses Matterport3D scenes and R2R-CE or RxR-CE episodes. Obtain the datasets from their upstream sources and follow the applicable access and license terms:

- [Matterport3D](https://niessner.github.io/Matterport/): request access and obtain the Habitat scene meshes.
- [VLN-CE datasets](https://jacobkrantz.github.io/vlnce/data): obtain R2R-CE v1-3 for R2R evaluation and RxR-CE for the English guide protocol.

This repository contains the fixed episode lists and protocol metadata. It does not include scene meshes, images, or copies of the upstream episode datasets.

## Obtain the evaluation inputs

Place scene meshes at `data/scene_datasets/mp3d/<scene>/<scene>.glb`. The scene directory is configured by `DATASET.SCENES_DIR` in the simulation task YAML files under `loopvln/simulation/extensions/config/`.

Extract the official episode packages. The preparation script expects these files in each upstream `val_unseen` directory:

```text
<r2r-v1-3>/val_unseen/
  val_unseen.json.gz
  val_unseen_gt.json.gz
<rxr>/val_unseen/
  val_unseen_guide.json.gz
  val_unseen_guide_gt.json.gz
```

The ground-truth files are needed to compute trajectory metrics, including nDTW and SDTW. Keep the episode and ground-truth versions paired.

## Prepare the evaluation episodes

From the repository root:

```bash
python scripts/prepare_evaluation.py r2r --source /path/to/r2r-v1-3/val_unseen
python scripts/prepare_evaluation.py rxr --source /path/to/rxr/val_unseen
```

For OpenNav-100, use the commonly used 100-episode files: download `val_unseen.json.gz` and `val_unseen_gt.json.gz` from the [OpenNav R2R-CE 100 folder](https://drive.google.com/drive/folders/1RvB3z8wi19saplpFYw07NwTdgVkBbH2G), and place both files in `data/datasets/opennav100/val_unseen/`.

The resulting layout is:

```text
data/datasets/
  r2r/val_unseen/          all 1,839 official R2R-CE v1-3 episodes
    val_unseen.json.gz
    val_unseen_gt.json.gz
  opennav100/val_unseen/   OpenNav-100
    val_unseen.json.gz
    val_unseen_gt.json.gz
  rxr/val_unseen/          all 3,669 English (en-US, en-IN) RxR-CE guide episodes
    val_unseen_guide.json.gz
    val_unseen_guide_gt.json.gz
```

The RxR subsets are selected at run time with an episode list; see [evaluation](evaluation.md).

`--output /path/to/datasets` changes the prepared-data root. If you use it, update `environment.data_path` in your method configuration and the corresponding ground-truth location in the simulation task configuration.

Model weights are separate from evaluation data; follow [inference](inference.md) for the matching base model and the LoopVLN adapter.
