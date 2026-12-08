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

def test_ste_quant_linear_pack_equivalence():
    from subbit.quantize import STEQuantLinear

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    dense = nn.Linear(128, 64, bias=True, device=device, dtype=torch.float16)
    calib_x = torch.randn(256, 128, device=device, dtype=torch.float32)
    h_cpu = ((calib_x.t() @ calib_x) / calib_x.shape[0]).cpu()

    ste = STEQuantLinear(dense, h_cpu=h_cpu, rank=64, mode="littlebit").to(device)
    packed = ste.to_packed()

    assert packed.weight_bytes() < dense.weight.nbytes
    x_test = torch.randn(4, 128, device=device, dtype=torch.float16)
    with torch.no_grad():
        y_ste = ste(x_test.float())
        y_packed = packed(x_test).float()

    rel_diff = (y_ste - y_packed).norm() / y_ste.norm().clamp_min(1e-6)
    assert rel_diff.item() < 0.02


def test_exact_topk_tail_kl_nonnegative():
    from subbit.quantize import _exact_topk_tail_kl

    torch.manual_seed(0)
    t_logits = torch.randn(2, 16, 256)
    t_lse = torch.logsumexp(t_logits, dim=-1)
    t_vals, t_ids = torch.topk(t_logits, k=64, dim=-1)

    kl_zero = _exact_topk_tail_kl(t_logits, t_vals, t_ids, t_lse)
    kl_shifted = _exact_topk_tail_kl(t_logits + 0.5 * torch.randn_like(t_logits), t_vals, t_ids, t_lse)

    assert abs(kl_zero.item()) < 1e-4
    assert kl_shifted.item() > 0.0

@pytest.mark.parametrize("split_k", [1, 2, 4, 8])
@pytest.mark.parametrize("with_bias", [False, True])
def test_triton_splitk_and_fused_bias(split_k: int, with_bias: bool):
    from subbit.format import pack_binary_matrix
    from subbit.kernel import binary_gemv, binary_gemv_reference

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    m, k = 256, 4096
    w = (torch.randint(0, 2, (m, k), device=device, dtype=torch.float16) * 2 - 1)
    w_packed = pack_binary_matrix(w)
    x = torch.randn(1, 1, k, device=device, dtype=torch.float16)
    in_scale = torch.randn(k, device=device, dtype=torch.float16) * 0.1
    out_scale = torch.randn(m, device=device, dtype=torch.float16) * 0.1
    bias = torch.randn(m, device=device, dtype=torch.float16) if with_bias else None

    y_ref = binary_gemv_reference(x, w_packed, out_scale=out_scale, in_scale=in_scale, bias=bias)
    y_out = binary_gemv(
        x, w_packed, out_scale=out_scale, in_scale=in_scale, bias=bias, split_k=split_k
    )

    assert torch.allclose(y_out, y_ref, atol=2e-2, rtol=2e-2)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_decode_matches_eager():
    from subbit.model import SubBitConfig, SubBitForCausalLM

    torch.manual_seed(0)
    cfg = SubBitConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_layers=2,
        num_heads=4,
        rank=64,
        max_seq_len=64,
        mode="littlebit",
    )
    model = SubBitForCausalLM(cfg, device="cuda").eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, 8), device="cuda")

    tokens_eager, _ = model.generate_with_metrics(prompt, max_new_tokens=16, use_cuda_graph=False)
    tokens_graph, _ = model.generate_with_metrics(prompt, max_new_tokens=16, use_cuda_graph=True)
    assert tokens_graph == tokens_eager

def test_quantize_blockwise_cpu_offload():
    from types import SimpleNamespace
    from subbit.layers import FactorizedBinaryLinear
    from subbit.quantize import quantize_model_blockwise

    class _DummyBlock(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.fc1 = nn.Linear(dim, dim, bias=False)
            self.fc2 = nn.Linear(dim, dim, bias=False)

        def forward(self, x, **_kwargs):
            return x + self.fc2(torch.relu(self.fc1(self.norm(x))))

    class _DummyCausalLM(nn.Module):
        def __init__(self, vocab: int = 128, dim: int = 64):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, dim)
            self.model.layers = nn.ModuleList([_DummyBlock(dim), _DummyBlock(dim)])
            self.model.norm = nn.LayerNorm(dim)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids, **_kwargs):
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            return SimpleNamespace(logits=self.lm_head(self.model.norm(h)))

    class _DummyTokenizer:
        def __call__(self, _text, return_tensors="pt", add_special_tokens=False):
            return {"input_ids": torch.randint(0, 128, (1, 128))}

    torch.manual_seed(0)
    target_dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = _DummyCausalLM().to(device="cpu", dtype=torch.float16).eval()

    count, dense_b, packed_b, errs = quantize_model_blockwise(
        model,
        _DummyTokenizer(),
        ["synthetic calibration text"] * 4,
        rank=32,
        mode="littlebit",
        block_steps=10,
        distill_steps=4,
        num_samples=4,
        seq_len=16,
        batch_size=2,
        offload=True,
        device=target_dev,
    )

    assert count == 4
    assert packed_b < dense_b
    assert len(errs) == 2
    assert isinstance(model.model.layers[0].fc1, FactorizedBinaryLinear)
    assert next(model.parameters()).device.type == target_dev


def test_telemetry_emit_jsonl_schema(tmp_path):
    import json
    from subbit.telemetry import emit_telemetry_record

    out_path = emit_telemetry_record(
        record_type="hf_ptq_runs",
        output_dir=tmp_path,
        run_id="testrun01",
        metrics={"base_model": "Qwen2.5-1.5B", "overall_decoder_bpw": 0.45, "subbit_ppl": 586.83},
    )
    assert out_path.exists()
    lines = out_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["run_id"] == "testrun01"
    assert row["record_type"] == "hf_ptq_runs"
    assert row["base_model"] == "Qwen2.5-1.5B"
    assert "timestamp_utc" in row
    assert "gpu_name" in row
    assert "subbit_version" in row