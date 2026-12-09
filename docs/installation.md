# Installation

Use separate environments for simulation and S1 inference. Version pins below describe the reference software dependencies.

## Simulation

The reference uses Python 3.8.20, PyTorch 2.1.0 with CUDA 12.1, Habitat-Sim 0.1.7, and Habitat-Lab 0.1.7. An NVIDIA driver compatible with CUDA 12.1 and headless OpenGL/EGL support are required for rendered simulation. Use an isolated environment; these older Habitat versions must not be installed into the model environment.

```bash
conda create -n loopvln-sim python=3.8.20 cmake ninja
conda activate loopvln-sim
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
python -m pip install 'setuptools==69.5.1' wheel
python -m pip install torch==2.1.0 torchvision==0.16.0 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r environments/simulation.txt
```

Install Habitat-Sim from its fixed revision in a directory of your choice. Follow the upstream Linux build prerequisites for your OS before compiling:

```bash
git clone --recursive https://github.com/facebookresearch/habitat-sim.git <habitat-sim-directory>
git -C <habitat-sim-directory> checkout 856d4b08c1a2632626bf0d205bf46471a99502b7
git -C <habitat-sim-directory> submodule update --init --recursive
```

Inside that checkout, run:

```bash
CMAKE_ARGS='-DCMAKE_POLICY_VERSION_MINIMUM=3.5' \
  python setup.py install --headless --with-bullet
```

Install Habitat-Lab and the explicit compatibility changes:

```bash
git clone https://github.com/facebookresearch/habitat-lab.git <habitat-lab-directory>
git -C <habitat-lab-directory> checkout d6ed1c0a0e786f16f261de2beafe347f4186d0d8
python scripts/patch_habitat.py <habitat-lab-directory>
python -m pip install -e <habitat-lab-directory> --no-deps
python -m pip install -e . --no-deps
```

The editable checkout makes `habitat_baselines` available alongside `habitat`. The patch changes the instruction sensor placeholder from `Discrete(0)` to `Discrete(1)` for Gym compatibility and removes an obsolete TensorFlow requirement. It does not change the sensor data or navigation dynamics.

Check imports before downloading large datasets:

```bash
python -c 'import habitat, habitat_sim; from loopvln.simulation.config.default import get_config; get_config("loopvln/simulation/config/r2r.yaml")'
```

Then follow [evaluation](evaluation.md) for scenes, task data, and a one-episode run.

## Model inference service

The reference environment uses Python 3.10.20, PyTorch 2.5.1/CUDA 12.4, Transformers 5.9.0, and PEFT 0.19.1. Follow [inference](inference.md) to install the model environment, load the base model and adapter, and check service readiness.
