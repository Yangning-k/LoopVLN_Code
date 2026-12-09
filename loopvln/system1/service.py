"""OpenAI-compatible HTTP service for the System 1 policy (Qwen3.5-4B with the LoopVLN adapter merged).

Run this module in the model environment to expose `/v1/chat/completions` and `/health`.
"""

from __future__ import annotations

import argparse
import base64
import io
import threading
import time
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    max_tokens: Optional[int] = 64
    temperature: Optional[float] = 0.0


app = FastAPI(title="LoopVLN System 1 Service")

# Global model state
_PROCESSOR = None
_MODEL = None
_DEVICE = "cuda:0"
# One request at a time on the model: Qwen-VL keeps per-call state (rope deltas) on the module, so concurrent
# requests from FastAPI's thread pool can corrupt each other.  The GPU serialises the work anyway.
_LOCK = threading.Lock()


def _decode_image(item: Dict[str, Any]) -> Optional[Image.Image]:
    url_data = item.get("image_url", {})
    url = url_data.get("url", "") if isinstance(url_data, dict) else str(item.get("image", ""))
    if not url.startswith("data:image"):
        return None
    try:
        return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
    except Exception as e:
        print(f"Error decoding base64 image: {e}")
        return None


def _extract_content(messages: List[ChatMessage]) -> tuple[List[Image.Image], List[Dict[str, Any]]]:
    """All images and the interleaved content (images and text in message order)."""
    images: List[Image.Image] = []
    content: List[Dict[str, Any]] = []
    for msg in messages:
        items = [{"type": "text", "text": msg.content}] if isinstance(msg.content, str) else (msg.content if isinstance(msg.content, list) else [])
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text":
                content.append({"type": "text", "text": str(item.get("text", ""))})
            elif item.get("type") in ("image", "image_url"):
                image = _decode_image(item)
                if image is not None:
                    images.append(image)
                    content.append({"type": "image", "image": image})
    return images, content


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ready" if _MODEL is not None else "loading",
        "device": _DEVICE,
        "cuda_memory_allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0,
        "cuda_memory_max_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0,
        "cuda_memory_reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 2) if torch.cuda.is_available() else 0,
    }


@app.post("/v1/chat/completions")
def chat_completions(request: ChatCompletionRequest) -> Dict[str, Any]:
    if _MODEL is None or _PROCESSOR is None:
        raise HTTPException(status_code=503, detail="Model is still loading.")

    t0 = time.time()
    images, content = _extract_content(request.messages)
    conversation = [{"role": "user", "content": content}]

    with _LOCK:
        return _complete(request, conversation, images, t0)


def _complete(request: ChatCompletionRequest, conversation: List[Dict[str, Any]], images: List[Image.Image], t0: float) -> Dict[str, Any]:
    try:
        text = _PROCESSOR.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        # A closed think block: the policy answers with its action chunk at once.
        text += "<think>\nFast reactive step.\n</think>\n"

        if images:
            inputs = _PROCESSOR(
                text=[text],
                images=images,
                padding=True,
                return_tensors="pt",
            ).to(_MODEL.device)
        else:
            inputs = _PROCESSOR(
                text=[text],
                padding=True,
                return_tensors="pt",
            ).to(_MODEL.device)

        max_new_tokens = request.max_tokens or 64
        with torch.no_grad():
            generated_ids = _MODEL.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=request.temperature if request.temperature and request.temperature > 0 else None,
                do_sample=bool(request.temperature and request.temperature > 0),
            )

        full_output = _PROCESSOR.batch_decode(generated_ids, skip_special_tokens=True)[0]
        # Extract assistant output after think block
        if "</think>" in full_output:
            response_content = full_output.split("</think>")[-1].strip()
        elif text in full_output:
            response_content = full_output[len(text):].strip()
        else:
            response_content = full_output.strip()

        latency = time.time() - t0
        return {
            "id": f"chatcmpl-system1-{int(time.time()*1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model or "qwen3.5-4b",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": response_content,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": len(inputs.input_ids[0]),
                "completion_tokens": len(generated_ids[0]) - len(inputs.input_ids[0]),
                "total_tokens": len(generated_ids[0]),
            },
            "latency_seconds": round(latency, 3),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=repr(exc))


def main() -> None:
    global _PROCESSOR, _MODEL, _DEVICE

    parser = argparse.ArgumentParser(description="Serve Qwen3.5-4B with the LoopVLN adapter as the System 1 policy")
    parser.add_argument("--model-path", default="Qwen/Qwen3.5-4B", help="Model identifier or local weights directory")
    parser.add_argument("--device", default="cuda:0", help="Torch device (e.g. cuda:0)")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface")
    parser.add_argument("--port", type=int, default=8000, help="Listening port")
    parser.add_argument("--adapter-path", default=None, help="LoRA adapter directory (peft) applied on top of --model-path")
    args = parser.parse_args()

    _DEVICE = args.device
    if _DEVICE.startswith("cuda"):
        # /health reads the current device's memory; without this every service opens a context on GPU 0.  (PEFT's
        # adapter loading needs torch_device below as well: safetensors reads "cuda" as GPU 0.)
        torch.cuda.set_device(_DEVICE)
    print(f"Loading Qwen3.5 processor from {args.model_path}...")
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    _PROCESSOR = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)

    print(f"Loading Qwen3.5 model onto {_DEVICE}...")
    t0 = time.time()
    _MODEL = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map=_DEVICE,
        trust_remote_code=True,
    )
    if args.adapter_path:
        from peft import PeftModel

        _MODEL = PeftModel.from_pretrained(_MODEL, args.adapter_path, torch_device=_DEVICE).merge_and_unload()
        print(f"Merged LoRA adapter {args.adapter_path}")
    _MODEL.eval()
    print(f"Model loaded successfully in {time.time() - t0:.2f}s!")

    print(f"Starting System 1 HTTP Server on {args.host}:{args.port}...")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
