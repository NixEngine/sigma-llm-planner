from __future__ import annotations

import struct
from pathlib import Path
import pytest
from sigma_llm_planner.cli import main as cli_main
from sigma_llm_planner.gguf_header import inspect_gguf_header
from sigma_llm_planner.mcp_server import handle_mcp_request
from sigma_llm_planner.planner import HOST_PRESETS, ModelWorkloadSpec, plan_llm_deployment


def _minimal_gguf_v3() -> bytes:
    key = b"general.architecture"
    val = b"llama"
    return (
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)
        + struct.pack("<Q", len(key)) + key
        + struct.pack("<I", 8)
        + struct.pack("<Q", len(val)) + val
    )


def test_gguf_header_valid_and_corrupt(tmp_path: Path) -> None:
    good = tmp_path / "toy.gguf"
    good.write_bytes(_minimal_gguf_v3())
    info = inspect_gguf_header(good)
    assert info["architecture"] == "llama"
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOPE0000")
    with pytest.raises(ValueError):
        inspect_gguf_header(bad)


def test_uma_vs_discrete_planning_and_mcp_protocol() -> None:
    spec = ModelWorkloadSpec(
        model_name="test-8b", architecture="llama", total_params_b=8.0, active_params_b=8.0,
        bits_per_weight=4.5, n_layers=32, n_kv_heads=8, head_dim=128, context_tokens=8192,
    )
    uma_plan = plan_llm_deployment(spec, HOST_PRESETS["lg-gram-16gb-iris-xe"])
    assert uma_plan["ok"] is True
    init = handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init is not None and init["result"]["protocolVersion"] == "2025-11-25"
    presets = handle_mcp_request(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "sigma_list_host_presets", "arguments": {}}}
    )
    assert presets is not None and presets["result"]["isError"] is False
    assert cli_main(["--self-test"]) == 0
