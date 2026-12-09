<div align="center">

# LoopVLN: A Dual-Brain Harness Coupling Reasoning and VLA Execution Loops for Agentic Vision-and-Language Navigation

Official implementation of **LoopVLN**.

[![arXiv](https://img.shields.io/badge/arXiv-2612.08956-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.08956)
[![Project Page](https://img.shields.io/badge/Project-Page-2b6cb0?logo=githubpages&logoColor=white)](https://yangning-k.github.io/LoopVLN/)
[![Model](https://img.shields.io/badge/Model-System%201%20adapter-f59e0b?logo=huggingface&logoColor=white)](https://huggingface.co/Njoker/LoopVLN_S1)
[![License](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey)](LICENSE)

</div>

## News

- **[2026-12-05]** 🚀 **Code and the System 1 adapter are released.** Inference and simulation evaluation are included; the adapter is `LoopVLN-S1.tar.gz` on [Hugging Face](https://huggingface.co/Njoker/LoopVLN_S1).
- **[2026-12-05]** 📄 **The paper is on arXiv:** [arXiv:2612.08956](https://arxiv.org/abs/2612.08956).

## Overview

LoopVLN is a dual-brain harness for vision-and-language navigation. A frozen reasoning model (**System 2**) runs the outer loop and selects navigation tools; a compact navigation VLA (**System 1**) executes each delegated subgoal in an inner loop of short action chunks. The harness monitors every step, reports back to System 2, and keeps a decoupled route memory.

<p align="center">
  <img src="assets/teaser.jpg" alt="LoopVLN overview: (a) one instruction followed by a trained policy, an agentic system, and LoopVLN; (b) success rate against VLM calls on OpenNav-100; (c) comparison with trained policies on R2R-CE and RxR-CE." width="100%">
</p>

This codebase includes:

- **[Simulation evaluation](docs/evaluation.md).** R2R-CE, RxR-CE, and OpenNav-100 in Habitat, with the fixed evaluation subsets, a run viewer, and per-run inspection.
- **[Inference](docs/inference.md).** The harness, the System 2 interface and prompt, and the System 1 service for the released adapter.

## Installation

```bash
git clone https://github.com/Yangning-k/LoopVLN_Code.git
cd LoopVLN_Code
```

Simulation and the System 1 service use separate environments (Python 3.8 and 3.10). Follow [installation](docs/installation.md) to create them; [中文快速开始](docs/quickstart_zh.md) gives the same steps in Chinese.

## Get started

1. Obtain the licensed scene and episode datasets and prepare the fixed evaluation subsets using [evaluation](docs/evaluation.md) and [data](docs/data.md).
2. Obtain the Qwen3.5-4B base model and the LoopVLN adapter (see [Model weights](#model-weights)), then start the System 1 service following [inference](docs/inference.md).
3. Choose a vision-capable Chat Completions service for System 2. Replace `system2.model: YOUR_S2_MODEL_ID` in the method YAML with your service's model ID, and check its supported reasoning parameters with [the configuration template](docs/inference.md#connect-the-navigation-application).
4. Run evaluation:

```bash
export OPENAI_API_KEY='<your-key>'
export OPENAI_BASE_URL='<your-OpenAI-compatible-endpoint>'
export LOOPVLN_S1_BASE_URL='http://127.0.0.1:8000/v1'

# OpenNav-100 (first fill in system2.model in configs/r2r.yaml)
python -m loopvln run --config configs/r2r.yaml --config configs/opennav100.yaml
```

| Benchmark | Config | Episodes |
| --- | --- | --- |
| R2R-CE val-unseen | `configs/r2r.yaml` | full split, or OpenNav-100 with `configs/opennav100.yaml` |
| RxR-CE (English guide) | `configs/rxr.yaml` | `configs/episodes/rxr_en1000.txt`, or the 100-episode subset `rxr_subset100.txt` evaluated by Uni-LaViRA |

Without `--episodes-file`, every episode of the configured dataset file is run. The default uses one simulation worker and one local S1 service; resources, dataset paths, and endpoints are configurable (see [evaluation](docs/evaluation.md)).

The command prints the run directory under `outputs/`. `python -m loopvln inspect <run-directory>` checks and summarizes it, and `python -m loopvln serve <run-directory>` opens a local viewer of every decision, System 1 chunk, and harness event at `http://127.0.0.1:9999`.

The System 2 prompt is [`loopvln/system2/prompt.txt`](loopvln/system2/prompt.txt); its runtime inputs and the System 1 prompt are described in [inference](docs/inference.md#prompts-and-runtime-inputs).

## Model weights

| Checkpoint | Use | Download |
| --- | --- | --- |
| LoopVLN System 1 adapter (LoRA on Qwen3.5-4B) | System 1 service for all evaluation runs | `LoopVLN-S1.tar.gz` on [Hugging Face](https://huggingface.co/Njoker/LoopVLN_S1) |
| Qwen3.5-4B | Base model of System 1 | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) |

System 2 is a frozen model reached through an OpenAI-compatible endpoint; no weights are released for it.

## Code map

| Paper | Code |
| --- | --- |
| Dual-brain harness: outer reasoning loop, navigation tools, inner execution loop, execution report | [`loopvln/harness/harness.py`](loopvln/harness/harness.py) (`LoopVLNHarness`) |
| Decoupled route memory, BACKTRACK targets, opening readings | [`loopvln/harness/route_memory.py`](loopvln/harness/route_memory.py) |
| System 2 interface and system prompt | [`loopvln/system2/`](loopvln/system2) |
| System 1 inputs (reference view and pixel marker, recent views, motion context), client, and model service | [`loopvln/system1/`](loopvln/system1) |
| Habitat environment, odometry, and the geometric moves of BACKTRACK | [`loopvln/simulation/`](loopvln/simulation) |

Tool budgets and route-memory thresholds (paper Tables A1 and A2) are the `harness` section of the method YAML.

## Reproducibility and requirements

- The simulation environment targets Habitat-Sim/Lab 0.1.7 and Python 3.8; the model environment uses Python 3.10. Keep these environments separate.
- A local S1 inference service requires a CUDA GPU; the reference 4B service occupies approximately 11 GB of GPU memory. Scene datasets and model downloads require additional storage.
- The agent observes RGB-D images and relative pose; see [observations](docs/evaluation.md#observations).

## Links

| Resource | Link |
| --- | --- |
| Paper | [arXiv:2612.08956](https://arxiv.org/abs/2612.08956) |
| Project page | [LoopVLN Project Page](https://yangning-k.github.io/LoopVLN/) |
| Model | [Hugging Face](https://huggingface.co/Njoker/LoopVLN_S1) (`LoopVLN-S1.tar.gz`) |

## Documentation

- [Installation](docs/installation.md) · [中文快速开始](docs/quickstart_zh.md)
- [Data](docs/data.md) · [Evaluation](docs/evaluation.md)
- [Inference](docs/inference.md)

## Citation

If you use LoopVLN in your research, please cite:

```bibtex
@misc{yang2026loopvln,
  title         = {{LoopVLN}: A Dual-Brain Harness Coupling Reasoning and {VLA}
                   Execution Loops for Agentic Vision-and-Language Navigation},
  author        = {Yang, Ning and He, Ziheng and Yang, Jianhua and Yang, Jiabing
                   and Ma, Qisen and Wang, Bing and Liu, Jing and Liu, Nianfeng
                   and Huang, Yan},
  year          = {2026},
  eprint        = {2612.08956},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.08956}
}
```

## License and acknowledgments

LoopVLN is released for non-commercial use under [CC BY-NC 4.0](LICENSE). Files adapted from VLN-CE and Object-Goal-Navigation keep their original MIT licenses. Applicable upstream licenses and attribution are preserved in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Dataset, base-model, and adapter distribution terms are described separately.
