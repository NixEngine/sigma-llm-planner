"""MCP 2025-11-25 JSON-RPC 2.0 Stdio Server for SIGMA-SSD-TIER GGUF & MoE Capacity Planner."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from typing import Any, Dict, Optional

from .gguf_header import inspect_gguf_header
from .planner import (
    HOST_PRESETS,
    HostHardwareProfile,
    ModelWorkloadSpec,
    plan_from_gguf_file,
    plan_llm_deployment,
)

MCP_PROTOCOL_VERSION = "2025-11-25"

MCP_TOOLS = [
    {
        "name": "sigma_inspect_gguf_header",
        "description": "Zero-copy binary GGUF v2/v3 header & tensor-quantization inspector (does not load multi-GB weights).",
        "inputSchema": {
            "type": "object",
            "required": ["gguf_path"],
            "properties": {
                "gguf_path": {"type": "string", "description": "Path to local .gguf file"},
                "scan_tensors": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "sigma_plan_ssd_tier",
        "description": "Compute T1 RAM / T1.5 UMA-VRAM / T2 NVMe Cold-Tier memory spill, thrashing risk & LM Studio / llama.cpp flags.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "gguf_path": {"type": "string"},
                "preset_id": {"type": "string", "default": "lg-gram-16gb-iris-xe"},
                "ram_gb": {"type": "number"},
                "is_unified_memory_uma": {"type": "boolean"},
                "dedicated_vram_gb": {"type": "number"},
                "ram_bandwidth_gb_s": {"type": "number"},
                "vram_bandwidth_gb_s": {"type": "number"},
                "nvme_read_mb_s": {"type": "number"},
                "os_reserve_gb": {"type": "number"},
                "model_name": {"type": "string"},
                "architecture": {"type": "string"},
                "file_size_gib": {"type": "number"},
                "total_params_b": {"type": "number", "default": 8.0},
                "active_params_b": {"type": "number"},
                "bits_per_weight": {"type": "number", "default": 4.58},
                "n_layers": {"type": "integer", "default": 32},
                "n_kv_heads": {"type": "integer", "default": 8},
                "head_dim": {"type": "integer", "default": 128},
                "context_tokens": {"type": "integer", "default": 8192},
                "kv_cache_quant": {"type": "string", "default": "Q8_0"},
                "profile": {"type": "string", "default": "balanced"},
            },
        },
    },
    {
        "name": "sigma_list_host_presets",
        "description": "List built-in UMA and discrete-GPU hardware presets for SIGMA-SSD-TIER planning.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


_HOST_OVERRIDE_KEYS = (
    "ram_gb",
    "is_unified_memory_uma",
    "dedicated_vram_gb",
    "ram_bandwidth_gb_s",
    "vram_bandwidth_gb_s",
    "nvme_read_mb_s",
    "os_reserve_gb",
)


def _arg_opt_str(args: Dict[str, Any], key: str, default: str = "") -> str:
    val = args.get(key)
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, str):
        raise ValueError(f"{key} must be a string")
    return val


def _arg_float(args: Dict[str, Any], key: str, default: float) -> float:
    val = args.get(key)
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{key} must be a finite number")
    return float(val)


def _arg_int(args: Dict[str, Any], key: str, default: int) -> int:
    val = args.get(key)
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{key} must be an integer")
    return int(val)


def _arg_bool(args: Dict[str, Any], key: str, default: bool) -> bool:
    val = args.get(key)
    if val is None:
        return default
    if not isinstance(val, bool):
        raise ValueError(f"{key} must be a boolean")
    return val


def _resolve_host_from_args(args: Dict[str, Any]) -> HostHardwareProfile:
    has_overrides = any(k in args and args[k] is not None for k in _HOST_OVERRIDE_KEYS)
    raw_preset = args.get("preset_id")
    preset_id = _arg_opt_str(args, "preset_id", "custom-host" if has_overrides else "lg-gram-16gb-iris-xe").strip()
    if not preset_id:
        raise ValueError("preset_id must be non-empty")
    if preset_id != "custom-host" and preset_id not in HOST_PRESETS:
        raise ValueError(f"Unknown preset_id {preset_id!r}; available: {sorted(HOST_PRESETS)}")
    base = HOST_PRESETS.get(preset_id, HOST_PRESETS["lg-gram-16gb-iris-xe"])
    if has_overrides or preset_id == "custom-host":
        if raw_preset is None:
            preset_id = "custom-host"
        ram_gb = _arg_float(args, "ram_gb", base.ram_gb)
        default_os_res = min(base.os_reserve_gb, max(0.5, ram_gb * 0.25))
        return HostHardwareProfile(
            preset_id=preset_id,
            ram_gb=ram_gb,
            is_unified_memory_uma=_arg_bool(args, "is_unified_memory_uma", base.is_unified_memory_uma),
            dedicated_vram_gb=_arg_float(args, "dedicated_vram_gb", base.dedicated_vram_gb),
            ram_bandwidth_gb_s=_arg_float(args, "ram_bandwidth_gb_s", base.ram_bandwidth_gb_s),
            vram_bandwidth_gb_s=_arg_float(args, "vram_bandwidth_gb_s", base.vram_bandwidth_gb_s),
            nvme_read_mb_s=_arg_float(args, "nvme_read_mb_s", base.nvme_read_mb_s),
            os_reserve_gb=_arg_float(args, "os_reserve_gb", default_os_res),
        )
    return base


def handle_mcp_request(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method = msg.get("method", "")
    msg_id = msg.get("id")
    if method.startswith("notifications/"):
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "sigma-llm-planner-mcp", "version": "1.0.0"},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name", "")
        args = params.get("arguments") or {}
        try:
            if name == "sigma_list_host_presets":
                payload: Dict[str, Any] = {
                    "ok": True,
                    "presets": {k: asdict(v) for k, v in HOST_PRESETS.items()},
                }
            elif name == "sigma_inspect_gguf_header":
                raw_path = _arg_opt_str(args, "gguf_path", "").strip()
                if not raw_path:
                    raise ValueError("gguf_path must be a non-empty string")
                payload = inspect_gguf_header(
                    raw_path,
                    scan_tensors=_arg_bool(args, "scan_tensors", True),
                )
            elif name == "sigma_plan_ssd_tier":
                host = _resolve_host_from_args(args)
                gguf_path = _arg_opt_str(args, "gguf_path", "").strip()
                if gguf_path:
                    payload = plan_from_gguf_file(
                        gguf_path,
                        host=host,
                        context_tokens=_arg_int(args, "context_tokens", 8192),
                        kv_cache_quant=_arg_opt_str(args, "kv_cache_quant", "Q8_0"),
                        profile=_arg_opt_str(args, "profile", "balanced"),
                    )
                else:
                    tot_b = _arg_float(args, "total_params_b", 8.0)
                    act_b = _arg_float(args, "active_params_b", tot_b)
                    spec = ModelWorkloadSpec(
                        model_name=_arg_opt_str(args, "model_name", "custom-llm"),
                        architecture=_arg_opt_str(args, "architecture", "llama"),
                        total_params_b=tot_b,
                        active_params_b=act_b,
                        bits_per_weight=_arg_float(args, "bits_per_weight", 4.58),
                        n_layers=_arg_int(args, "n_layers", 32),
                        n_kv_heads=_arg_int(args, "n_kv_heads", 8),
                        head_dim=_arg_int(args, "head_dim", 128),
                        context_tokens=_arg_int(args, "context_tokens", 8192),
                        kv_cache_quant=_arg_opt_str(args, "kv_cache_quant", "Q8_0"),
                        profile=_arg_opt_str(args, "profile", "balanced"),
                        file_size_gib=_arg_float(args, "file_size_gib", 0.0),
                    )
                    payload = plan_llm_deployment(spec, host)
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                }
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                    "structuredContent": payload,
                    "isError": False,
                },
            }
        except Exception as exc:
            err_obj = {"ok": False, "error": str(exc)}
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(err_obj, ensure_ascii=False)}],
                    "structuredContent": err_obj,
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Unsupported JSON-RPC method: {method}"},
    }


def main() -> int:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except Exception as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        out = handle_mcp_request(req)
        if out is not None:
            sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
