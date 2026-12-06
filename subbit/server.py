from __future__ import annotations

import gc
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from subbit.format import load_subbit_checkpoint, save_subbit_checkpoint
from subbit.model import SubBitConfig, SubBitForCausalLM

DEFAULT_MODEL_DIR = Path(os.getenv("SUBBIT_MODEL_DIR", "./checkpoints/demo-v1"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class RuntimeState:
    def __init__(self) -> None:
        self.model: SubBitForCausalLM | None = None
        self.model_dir: Path = DEFAULT_MODEL_DIR
        self.lock = Lock()

    def load_or_bootstrap(self, target_dir: Path) -> None:
        with self.lock:
            if not (target_dir / "model.safetensors").exists():
                demo = SubBitForCausalLM(SubBitConfig(), device=DEVICE, init_random=True)
                save_subbit_checkpoint(demo, target_dir)
                del demo
                gc.collect()
                if DEVICE == "cuda":
                    torch.cuda.empty_cache()

            old_model = self.model
            self.model = load_subbit_checkpoint(target_dir, device=DEVICE)
            self.model_dir = target_dir
            if old_model is not None:
                del old_model
                gc.collect()
                if DEVICE == "cuda":
                    torch.cuda.empty_cache()


state = RuntimeState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.load_or_bootstrap(DEFAULT_MODEL_DIR)
    yield


app = FastAPI(title="subbit-runtime Tier 2 Server", version="0.1.0", lifespan=lifespan)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "subbit-local"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=32, ge=2, le=256)


class ReloadRequest(BaseModel):
    checkpoint_dir: str


def _encode_bytes(text: str, vocab_size: int) -> torch.Tensor:
    """Zero-download UTF-8 byte tokenizer for local runtime smoke tests."""
    ids = [b % vocab_size for b in text.encode("utf-8")[:128]] or [1]
    return torch.tensor([ids], dtype=torch.long, device=DEVICE)


@app.get("/health")
def health():
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    stats = state.model.linear_weight_stats()
    return {
        "status": "ok",
        "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
        "model_version": state.model.config.model_version,
        "mode": state.model.config.mode,
        "checkpoint_dir": str(state.model_dir),
        "vram_pinned_mb": round(torch.cuda.memory_allocated() / 1024**2, 2) if DEVICE == "cuda" else 0.0,
        **{k: round(v, 3) for k, v in stats.items()},
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    prompt = "\n".join(m.content for m in req.messages)
    input_ids = _encode_bytes(prompt, state.model.config.vocab_size)

    with state.lock:
        token_ids, metrics = state.model.generate_with_metrics(
            input_ids, max_new_tokens=req.max_tokens
        )

    return {
        "id": f"chatcmpl-subbit-{int(time.time())}",
        "object": "chat.completion",
        "model": state.model.config.model_version,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": f"[subbit-runtime demo tokens={len(token_ids)}] ids={token_ids[:12]}",
                },
                "finish_reason": "length",
            }
        ],
        "usage": {
            "prompt_tokens": int(input_ids.shape[1]),
            "completion_tokens": len(token_ids),
            "total_tokens": int(input_ids.shape[1]) + len(token_ids),
        },
        "runtime_metrics": metrics,
    }


@app.post("/admin/reload")
def reload_checkpoint(req: ReloadRequest):
    target = Path(req.checkpoint_dir)
    if not (target / "model.safetensors").exists():
        raise HTTPException(status_code=404, detail=f"No safetensors found in {target}")
    state.load_or_bootstrap(target)
    return {"status": "reloaded", "checkpoint_dir": str(target), "model_version": state.model.config.model_version}

def main() -> None:
    import uvicorn

    uvicorn.run("subbit.server:app", host="127.0.0.1", port=8000)