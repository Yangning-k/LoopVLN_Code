# Run LoopVLN inference

LoopVLN uses a local S1 policy service and a separately configured high-level S2 model provider.

## Model environment

Run these commands from the repository root on the GPU host:

```bash
conda env create -f environments/model.yaml
conda activate loopvln-model
python -m pip install -r environments/model-requirements.txt
python -m pip install -e .
```

The reference stack uses Python 3.10.20, PyTorch 2.5.1 with CUDA 12.4, Transformers 5.9.0, and PEFT 0.19.1. Use an NVIDIA driver compatible with CUDA 12.4. The reference 4B service occupies approximately 11 GB of GPU memory; leave room for request processing. The model host does not need Habitat. Keep the simulation and model environments separate, as described in [installation](installation.md).

## Base model and adapter

Obtain [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) and the separate LoopVLN model artifact, `LoopVLN-S1.tar.gz`, from [Hugging Face](https://huggingface.co/Njoker/LoopVLN_S1); it extracts to `LoopVLN-model/`. The base-model directory must contain its model weights, configuration, tokenizer, and image-processor files. The LoopVLN adapter directory must contain `adapter_config.json` and `adapter_model.safetensors`.

Use the base model and processor identified by the model artifact's `base_model_manifest.json`. The artifact's `SHA256SUMS` verifies its included files; from that artifact directory, run:

```bash
sha256sum -c SHA256SUMS
```

Base weights retain their upstream terms. The adapter requires the matching base model; without `--adapter-path`, the service runs only the base model.

## Start and check S1

In the model environment, from the repository root:

```bash
python -m loopvln.system1.service \
  --model-path /path/to/Qwen3.5-4B \
  --adapter-path /path/to/LoopVLN-adapter \
  --device cuda:0 --host 127.0.0.1 --port 8000
```

The service loads the base model in bfloat16, merges the supplied adapter, and starts listening after loading completes.

In another terminal, check readiness:

```bash
curl --fail http://127.0.0.1:8000/health
```

Wait for a JSON response with `"status": "ready"`. The response also identifies the device and GPU memory usage. Requests go to `http://127.0.0.1:8000/v1/chat/completions`. The service binds to loopback by default; an application on another host can use an SSH tunnel to this port.

## Connect the navigation application

In the simulation environment:

```bash
export LOOPVLN_S1_BASE_URL='http://127.0.0.1:8000/v1'
export OPENAI_API_KEY='<your-high-level-model-key>'
export OPENAI_BASE_URL='<your-OpenAI-compatible-endpoint>'
```

The bundled S1 service does not require an API credential. If a separate authenticated gateway fronts S1, set `LOOPVLN_S1_API_KEY` for that gateway. Keep credentials in environment variables rather than configuration files.

The S2 endpoint must support Chat Completions with system messages and multiple image inputs. `OPENAI_BASE_URL` is the service's API root, typically ending in `/v1`, not the `/chat/completions` route.

Before running, replace the model placeholder in the selected method YAML. The corresponding configuration template is:

```yaml
system2:
  model: YOUR_S2_MODEL_ID
  api_key_env: OPENAI_API_KEY
  base_url_env: OPENAI_BASE_URL
  routine_effort: medium       # routine decisions, at most routine_max_tokens
  reasoning_effort: medium     # the first decision and decisions after a no-progress report or a harness notice
  reasoning_switch: effort
```

All S2 decisions use medium reasoning effort with a 16,384-token output limit. The first decision and decisions after a no-progress execution report or a harness notice use the separate `reasoning_*` settings (also medium, 16,384 tokens, 300 s timeout), at most twelve times per episode; set `routine_effort` or `routine_max_tokens` lower to give routine decisions a smaller budget. The request sends `max_completion_tokens` and `reasoning_effort`; set the model ID and request options according to your service's documentation. `reasoning_switch: enable_thinking` sends that flag instead, while `model_suffix` selects a separately named reasoning model (`reasoning_model_suffix`). For a model that answers image coordinates on a 0-1000 grid, set `pixel_frame: norm1000`.

Use the released configurations in `configs/r2r.yaml` and `configs/rxr.yaml`. System 1 uses greedy decoding (`temperature=0`) with a 24-token response limit. Its input is the reference view with the optional pixel marker, up to three recent views, the current view, and the motion context (the reference view's direction, forward travel, and net heading change since the sub-instruction was given).

## Prompts and runtime inputs

The exact S2 system message is stored in [`prompt.txt`](../loopvln/system2/prompt.txt). It defines the planner role, the navigation tools, route memory, opening readings, stopping criteria, and the structured JSON output. The navigation instruction, observed images, past observations, route history, step budget, and currently available actions are assembled separately into the user message.

S1's inference prompt is the `PROMPT` constant and `prompt()` function in [`inputs.py`](../loopvln/system1/inputs.py). It receives a sub-instruction, the reference/recent/current images, an optional pixel marker, and the motion context, and returns one to four primitive actions, optionally ending with DONE or LOST. It is sent as user-message content, not as a separate S2 system message.

Continue with [simulation evaluation](evaluation.md). For multi-GPU evaluation, launch one S1 service per selected GPU and use the documented resource configuration.
