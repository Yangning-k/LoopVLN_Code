# Third-party notices

LoopVLN's own source code is licensed under CC BY-NC 4.0 (`LICENSE`). Files adapted from third parties keep their original licenses, as stated in their headers and below. This file preserves attribution for reused code; it is not an endorsement by the upstream authors.

## Simulation integration

Some files under `loopvln/simulation/` are adapted from the following MIT-licensed projects. Each adapted file names its source in its header; the license texts are in `licenses/`.

| Files | Source | License |
| --- | --- | --- |
| `config/default.py`, `common/env_utils.py`, `extensions/config/default.py`, `extensions/measures.py`, `extensions/task.py` | [VLN-CE](https://github.com/jacobkrantz/VLN-CE), Copyright (c) 2020 Jacob Krantz, Erik Wijmans, Arjun Majumdar, Dhruv Batra, Stefan Lee | MIT, `licenses/VLN-CE-MIT.txt` |
| `local_planner.py` (`get_mask` and the fast-marching distance field), `extensions/sensors.py` (floor-plane pose convention) | [Object-Goal-Navigation](https://github.com/devendrachaplot/Object-Goal-Navigation), Copyright (c) 2020 Devendra Chaplot | MIT, `licenses/Object-Goal-Navigation-MIT.txt` |

The task YAML files follow the VLN-CE task format. The remaining simulation code is LoopVLN's own.

## External dependencies

Habitat-Sim, Habitat-Lab, NumPy, PyTorch, Transformers, and PEFT remain separately licensed dependencies. Installation instructions reference their upstream sources. Their names and licenses do not grant permission to redistribute datasets or third-party model weights.

## Evaluation episode lists

`configs/episodes/rxr_subset100.txt` lists the 100 English RxR-CE val-unseen episode IDs of the evaluation subset released with Uni-LaViRA (`sim-code/habitat/data/datasets/stratified_samples/vlnce_rxr.json` in <https://github.com/NJU-R-L-Group-Embodied-Lab/uni-lavira-code>, CC BY-NC-SA 4.0), so that results can be compared on the same episodes. Only the episode IDs are reused. `configs/episodes/rxr_en1000.txt` was sampled for this work. None of these files contains scene, instruction, or trajectory data.

## Data and models

Matterport3D scenes require acceptance of their original terms. R2R, RxR, and their evaluation annotations retain their upstream terms. Refer to `docs/data.md` for obtaining the evaluation inputs. The base model and LoopVLN adapter have separate model cards and licensing information in the accompanying model artifact.
