"""CLI entry point for sigma-llm-planner."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .mcp_server import main as mcp_main
from .planner import HOST_PRESETS, ModelWorkloadSpec, plan_from_gguf_file, plan_llm_deployment


def run_self_test() -> Dict[str, object]:
    # 1. Dense 70B Q4_K on 16 GB UMA LG Gram -> cold NVMe spill + 0 GPU layers
    dense_70b = ModelWorkloadSpec(
        model_name="Llama-3-70B-Q4_K_M",
        total_params_b=70.6,
        active_params_b=70.6,
        bits_per_weight=4.58,
        n_layers=80,
        n_kv_heads=8,
        head_dim=128,
        context_tokens=8192,
        kv_cache_quant="Q8_0",
    )
    p1 = plan_llm_deployment(dense_70b, HOST_PRESETS["lg-gram-16gb-iris-xe"])
    assert p1["runtime_recommendations"]["lm_studio_preset"]["gpu_offload_layers"] == 0
    assert p1["tiers_gib"]["T2_cold_nvme_ssd_spill_gib"] > 20.0

    # 2. MoE 30B-A3B Q4_K on 16 GB UMA LG Gram -> MoE cold-tier viable
    moe_30b = ModelWorkloadSpec(
        model_name="Qwen3-30B-A3B-Q4_K_M",
        total_params_b=30.5,
        active_params_b=3.3,
        bits_per_weight=4.58,
        n_layers=48,
        n_kv_heads=4,
        head_dim=128,
        context_tokens=8192,
        kv_cache_quant="Q8_0",
    )
    p2 = plan_llm_deployment(moe_30b, HOST_PRESETS["lg-gram-16gb-iris-xe"])
    assert p2["performance_projection"]["deployment_regime"] == "MOE_SSD_COLD_TIER_VIABLE"
    return {"ok": True, "self_test": "PASSED", "dense_regime": p1["performance_projection"]["deployment_regime"], "moe_regime": p2["performance_projection"]["deployment_regime"]}


from typing import Dict  # noqa: E402


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SIGMA-SSD-TIER GGUF & MoE Memory/NVMe Cold-Tier Planner")
    ap.add_argument("--mcp", action="store_true", help="Run MCP 2025-11-25 stdio JSON-RPC server")
    ap.add_argument("--self-test", action="store_true", help="Execute deterministic physics & bounds self-test")
    ap.add_argument("--gguf", type=str, default="", help="Path to local .gguf model file")
    ap.add_argument("--preset", type=str, default="lg-gram-16gb-iris-xe", choices=sorted(HOST_PRESETS))
    ap.add_argument("--params-b", type=float, default=8.0)
    ap.add_argument("--active-params-b", type=float, default=0.0)
    ap.add_argument("--bpw", type=float, default=4.58)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--kv-quant", type=str, default="Q8_0", choices=["FP16", "BF16", "Q8_0", "Q4_0"])
    ap.add_argument("--profile", type=str, default="balanced", choices=["quiet", "balanced", "sprint"])
    args = ap.parse_args(argv)

    if args.mcp:
        return mcp_main()
    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    if args.gguf:
        res = plan_from_gguf_file(
            args.gguf,
            preset_id=args.preset,
            context_tokens=args.context,
            kv_cache_quant=args.kv_quant,
            profile=args.profile,
        )
    else:
        act = args.active_params_b if args.active_params_b > 0 else args.params_b
        spec = ModelWorkloadSpec(
            total_params_b=args.params_b,
            active_params_b=act,
            bits_per_weight=args.bpw,
            context_tokens=args.context,
            kv_cache_quant=args.kv_quant,
            profile=args.profile,
        )
        res = plan_llm_deployment(spec, HOST_PRESETS[args.preset])
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
