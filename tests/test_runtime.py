from pathlib import Path

import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient

from subbit.format import (
    load_subbit_checkpoint,
    pack_binary_matrix,
    save_subbit_checkpoint,
    unpack_binary_matrix,
)
from subbit.kernel import binary_gemv, binary_gemv_reference
from subbit.layers import FactorizedBinaryLinear, LatentKVCache
from subbit.model import SubBitConfig, SubBitForCausalLM


def test_pack_unpack_roundtrip():
    torch.manual_seed(0)
    mat = torch.randint(0, 2, (128, 256), dtype=torch.float16) * 2 - 1
    packed = pack_binary_matrix(mat)
    assert packed.shape == (256 // 32, 128)
    assert packed.dtype == torch.int32
    unpacked = unpack_binary_matrix(packed)
    assert torch.equal(mat, unpacked)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel test")
@pytest.mark.parametrize("mode", ["littlebit", "nanoquant"])
def test_triton_matches_reference(mode):
    torch.manual_seed(7)
    layer = FactorizedBinaryLinear(1024, 512, rank=128, mode=mode, device="cuda")
    x = torch.randn(1024, device="cuda", dtype=torch.float16)

    y_tri = layer(x)
    z_ref = binary_gemv_reference(x, layer.V_packed_t, out_scale=layer.l, in_scale=layer.g)
    y_ref = binary_gemv_reference(z_ref, layer.U_packed_t, out_scale=layer.h, in_scale=None)
    assert torch.allclose(y_tri, y_ref, atol=1e-2, rtol=1e-2)


def test_from_dense_svd_and_checkpoint_roundtrip(tmp_path: Path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dense = nn.Linear(256, 128, bias=False, device=device, dtype=torch.float16)
    compressed = FactorizedBinaryLinear.from_dense_svd(dense, rank=64, mode="nanoquant")
    assert compressed.weight_bytes() < dense.weight.nbytes

    cfg = SubBitConfig(hidden_size=256, intermediate_size=512, num_layers=2, num_heads=4, rank=64)
    model = SubBitForCausalLM(cfg, device=device, init_random=True)
    save_subbit_checkpoint(model, tmp_path / "ckpt-v1")
    reloaded = load_subbit_checkpoint(tmp_path / "ckpt-v1", device=device)

    ids = torch.randint(0, cfg.vocab_size, (1, 8), device=device)
    with torch.inference_mode():
        assert torch.allclose(model(ids), reloaded(ids), atol=1e-2, rtol=1e-2)


def test_latent_kv_cache_compression():
    cache = LatentKVCache(num_layers=8, max_seq_len=512, rank=256, device="cpu")
    assert cache.memory_bytes() * 8 == cache.standard_fp16_bytes(hidden_size=2048)


def test_fastapi_endpoints(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("SUBBIT_MODEL_DIR", str(tmp_path / "api-v1"))
    from subbit import server

    server.DEFAULT_MODEL_DIR = tmp_path / "api-v1"
    with TestClient(server.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        resp = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "check engine status"}], "max_tokens": 8},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["usage"]["completion_tokens"] == 8
        assert "decode_tok_s" in body["runtime_metrics"]