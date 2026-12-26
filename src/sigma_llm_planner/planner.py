"""SIGMA-SSD-TIER T0/T1/T1.5/T2 UMA & NVMe Cold-Tier Capacity & Throughput Planner."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

from .gguf_header import inspect_gguf_header

KV_BYTES_PER_ELEMENT: Dict[str, float] = {
    "FP16": 2.0,
    "BF16": 2.0,
    "Q8_0": 1.0625,
    "Q4_0": 0.5625,
}

VALID_PROFILES = {"quiet", "balanced", "sprint"}


def _require_finite_pos(name: str, val: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be numeric")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0 (got {val!r})")
    return f


def _require_finite_nonneg(name: str, val: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be numeric")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0 (got {val!r})")
    return f


@dataclass(frozen=True)
class HostHardwareProfile:
    preset_id: str = "lg-gram-16gb-iris-xe"
    ram_gb: float = 16.0
    is_unified_memory_uma: bool = True
    dedicated_vram_gb: float = 0.0
    ram_bandwidth_gb_s: float = 68.0
    vram_bandwidth_gb_s: float = 0.0
    nvme_read_mb_s: float = 2800.0
    os_reserve_gb: float = 4.2

    def __post_init__(self) -> None:
        if not self.preset_id or not str(self.preset_id).strip():
            raise ValueError("preset_id must be non-empty")
        ram = _require_finite_pos("ram_gb", self.ram_gb)
        vram = _require_finite_nonneg("dedicated_vram_gb", self.dedicated_vram_gb)
        _require_finite_pos("ram_bandwidth_gb_s", self.ram_bandwidth_gb_s)
        _require_finite_nonneg("vram_bandwidth_gb_s", self.vram_bandwidth_gb_s)
        _require_finite_pos("nvme_read_mb_s", self.nvme_read_mb_s)
        os_res = _require_finite_nonneg("os_reserve_gb", self.os_reserve_gb)
        if os_res >= ram:
            raise ValueError(f"os_reserve_gb ({os_res}) must be strictly less than ram_gb ({ram})")
        if not self.is_unified_memory_uma and vram > 0.0 and self.vram_bandwidth_gb_s <= 0.0:
            object.__setattr__(self, "vram_bandwidth_gb_s", 256.0)


HOST_PRESETS: Dict[str, HostHardwareProfile] = {
    "lg-gram-16gb-iris-xe": HostHardwareProfile(
        preset_id="lg-gram-16gb-iris-xe",
        ram_gb=16.0,
        is_unified_memory_uma=True,
        dedicated_vram_gb=0.0,
        ram_bandwidth_gb_s=68.2,
        vram_bandwidth_gb_s=0.0,
        nvme_read_mb_s=2800.0,
        os_reserve_gb=4.2,
    ),
    "ultrabook-32gb-uma-apu": HostHardwareProfile(
        preset_id="ultrabook-32gb-uma-apu",
        ram_gb=32.0,
        is_unified_memory_uma=True,
        dedicated_vram_gb=0.0,
        ram_bandwidth_gb_s=120.0,
        vram_bandwidth_gb_s=0.0,
        nvme_read_mb_s=4800.0,
        os_reserve_gb=5.0,
    ),
    "workstation-32gb-rtx4070-12gb": HostHardwareProfile(
        preset_id="workstation-32gb-rtx4070-12gb",
        ram_gb=32.0,
        is_unified_memory_uma=False,
        dedicated_vram_gb=12.0,
        ram_bandwidth_gb_s=76.8,
        vram_bandwidth_gb_s=504.0,
        nvme_read_mb_s=5500.0,
        os_reserve_gb=5.0,
    ),
    "workstation-64gb-rtx4090-24gb": HostHardwareProfile(
        preset_id="workstation-64gb-rtx4090-24gb",
        ram_gb=64.0,
        is_unified_memory_uma=False,
        dedicated_vram_gb=24.0,
        ram_bandwidth_gb_s=89.6,
        vram_bandwidth_gb_s=1008.0,
        nvme_read_mb_s=7000.0,
        os_reserve_gb=6.0,
    ),
}


@dataclass(frozen=True)
class ModelWorkloadSpec:
    model_name: str = "custom-gguf-model"
    architecture: str = "llama"
    total_params_b: float = 8.0
    active_params_b: float = 8.0
    bits_per_weight: float = 4.58
    n_layers: int = 32
    n_kv_heads: int = 8
    head_dim: int = 128
    context_tokens: int = 8192
    kv_cache_quant: str = "Q8_0"
    profile: str = "balanced"
    file_size_gib: float = 0.0

    def __post_init__(self) -> None:
        tot = _require_finite_pos("total_params_b", self.total_params_b)
        act = _require_finite_pos("active_params_b", self.active_params_b)
        if act > tot * 1.0001:
            raise ValueError(f"active_params_b ({act}) cannot exceed total_params_b ({tot})")
        bpw = _require_finite_pos("bits_per_weight", self.bits_per_weight)
        if bpw < 1.0 or bpw > 64.0:
            raise ValueError(f"bits_per_weight ({bpw}) must be in [1.0, 64.0]")
        for int_name, val, lo, hi in (
            ("n_layers", self.n_layers, 1, 512),
            ("n_kv_heads", self.n_kv_heads, 1, 512),
            ("head_dim", self.head_dim, 8, 2048),
            ("context_tokens", self.context_tokens, 64, 2_097_152),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
                raise ValueError(f"{int_name} must be an integer in [{lo}, {hi}] (got {val!r})")
        kv_q = str(self.kv_cache_quant).strip().upper()
        if kv_q not in KV_BYTES_PER_ELEMENT:
            raise ValueError(f"Unsupported kv_cache_quant {self.kv_cache_quant!r}; choose from {sorted(KV_BYTES_PER_ELEMENT)}")
        object.__setattr__(self, "kv_cache_quant", kv_q)
        prof = str(self.profile).strip().lower()
        if prof not in VALID_PROFILES:
            raise ValueError(f"Unsupported profile {self.profile!r}; choose from {sorted(VALID_PROFILES)}")
        object.__setattr__(self, "profile", prof)
        _require_finite_nonneg("file_size_gib", self.file_size_gib)


def plan_llm_deployment(model: ModelWorkloadSpec, host: HostHardwareProfile) -> Dict[str, Any]:
    """
    Compute T0/T1/T1.5/T2 memory allocation, SSD cold-tier spill, WDDM UMA offload guard,
    and realistic token/s throughput bounds under SIGMA-SSD-TIER v1 physics.
    """
    is_moe = model.active_params_b < (model.total_params_b * 0.90)
    est_weights_gib = (
        model.file_size_gib
        if model.file_size_gib > 0.0
        else (model.total_params_b * 1e9 * (model.bits_per_weight / 8.0) * 1.03) / (1024.0 ** 3)
    )
    active_weights_gib = est_weights_gib * min(1.0, model.active_params_b / model.total_params_b)

    kv_elem_bytes = KV_BYTES_PER_ELEMENT[model.kv_cache_quant]
    # K + V tensors across layers
    kv_cache_bytes = (
        2.0
        * float(model.n_layers)
        * float(model.n_kv_heads)
        * float(model.head_dim)
        * float(model.context_tokens)
        * kv_elem_bytes
    )
    kv_cache_gib = kv_cache_bytes / (1024.0 ** 3)
    compute_overhead_gib = 0.35 + (0.04 * min(32.0, model.active_params_b))

    profile_budget_mult = {"quiet": 0.80, "balanced": 0.90, "sprint": 0.97}[model.profile]
    usable_system_ram_gib = max(0.5, (host.ram_gb - host.os_reserve_gb) * profile_budget_mult)
    usable_vram_gib = 0.0 if host.is_unified_memory_uma else max(0.0, host.dedicated_vram_gb - 0.6)

    total_footprint_gib = est_weights_gib + kv_cache_gib + compute_overhead_gib
    hot_token_working_set_gib = active_weights_gib + min(kv_cache_gib, 1.5) + compute_overhead_gib

    # T1.5 GPU / UMA Offload logic:
    # On UMA (e.g., Intel Iris Xe on LG Gram), forcing WDDM GPU offload when footprint > 65% of usable RAM
    # causes double-buffering / page-fault competition for the exact same physical LPDDR4x!
    if host.is_unified_memory_uma:
        if model.profile == "quiet" or total_footprint_gib > (usable_system_ram_gib * 0.65):
            gpu_layers = 0
            t1_5_gpu_gib = 0.0
            uma_advisory = "GPU offload disabled (0 layers): UMA shared-memory host avoids WDDM/RAM contention."
        else:
            gpu_layers = max(0, min(model.n_layers, int(model.n_layers * 0.35)))
            t1_5_gpu_gib = round(est_weights_gib * (gpu_layers / float(model.n_layers)), 3)
            uma_advisory = "Conservative partial UMA offload fits safely inside RAM budget."
    else:
        if usable_vram_gib <= 0.25 or model.profile == "quiet":
            gpu_layers = 0
            t1_5_gpu_gib = 0.0
        else:
            vram_for_weights = max(0.0, usable_vram_gib - min(kv_cache_gib, usable_vram_gib * 0.35) - 0.3)
            frac = min(1.0, vram_for_weights / max(0.01, est_weights_gib))
            gpu_layers = int(math.floor(model.n_layers * frac))
            t1_5_gpu_gib = round(min(usable_vram_gib, est_weights_gib * (gpu_layers / float(model.n_layers))), 3)
        uma_advisory = f"Discrete GPU VRAM offload: {gpu_layers}/{model.n_layers} layers in dedicated VRAM."

    remaining_weights_after_vram = max(0.0, est_weights_gib - (0.0 if host.is_unified_memory_uma else t1_5_gpu_gib))
    ram_demand_gib = remaining_weights_after_vram + kv_cache_gib + compute_overhead_gib
    t1_hot_ram_gib = min(usable_system_ram_gib, ram_demand_gib)
    t2_cold_nvme_spill_gib = max(0.0, ram_demand_gib - usable_system_ram_gib)

    # Per-token cold SSD read traffic & throughput estimation
    nvme_gb_s = host.nvme_read_mb_s / 1024.0
    vram_share = 0.0 if host.is_unified_memory_uma or est_weights_gib <= 0 else min(1.0, t1_5_gpu_gib / est_weights_gib)
    active_vram_gib = active_weights_gib * vram_share
    active_host_gib = max(0.0, active_weights_gib - active_vram_gib)

    ram_for_weights = max(0.2, usable_system_ram_gib - min(kv_cache_gib, usable_system_ram_gib * 0.4) - compute_overhead_gib)
    if t2_cold_nvme_spill_gib <= 0.0:
        cold_ssd_read_per_token_gib = 0.0
    elif is_moe:
        # MoE pager keeps router + hot experts in RAM; cold expert misses stream only active delta
        cold_miss_prob = min(0.85, max(0.10, 1.0 - (ram_for_weights / max(0.01, remaining_weights_after_vram))))
        cold_ssd_read_per_token_gib = active_host_gib * cold_miss_prob * 0.45
    else:
        # Dense autoregressive step touches nearly every cold spilled weight shard every single token!
        cold_ssd_read_per_token_gib = max(0.0, active_host_gib - ram_for_weights)

    active_ram_gib = max(0.0, active_host_gib - cold_ssd_read_per_token_gib)
    t_vram = (active_vram_gib / host.vram_bandwidth_gb_s) if (active_vram_gib > 0 and host.vram_bandwidth_gb_s > 0) else 0.0
    t_ram = (active_ram_gib / host.ram_bandwidth_gb_s) if active_ram_gib > 0 else 0.0
    t_ssd = (cold_ssd_read_per_token_gib / max(0.1, nvme_gb_s * 0.72)) if cold_ssd_read_per_token_gib > 0 else 0.0
    t_compute = 0.003 * model.active_params_b

    step_sec = max(0.002, t_vram + t_ram + t_ssd + t_compute)
    ideal_tok_s = 1.0 / step_sec
    tok_s_low = round(max(0.05, ideal_tok_s * 0.58), 2)
    tok_s_high = round(max(0.10, ideal_tok_s * 0.88), 2)

    if t2_cold_nvme_spill_gib == 0.0 and not host.is_unified_memory_uma and gpu_layers == model.n_layers:
        regime = "FULL_VRAM_RESIDENT"
    elif t2_cold_nvme_spill_gib == 0.0:
        regime = "SAFE_IN_RAM_OR_HYBRID"
    elif is_moe and hot_token_working_set_gib <= usable_system_ram_gib:
        regime = "MOE_SSD_COLD_TIER_VIABLE"
    elif t2_cold_nvme_spill_gib <= usable_system_ram_gib * 0.75:
        regime = "DENSE_SSD_MMAP_SLOW_FALLBACK"
    else:
        regime = "HIGH_THRASHING_PAGEFAULT_RISK"

    rec_ctx = (
        min(model.context_tokens, 4096)
        if t2_cold_nvme_spill_gib > 0 and model.context_tokens > 4096
        else model.context_tokens
    )
    rec_kv_q = "Q8_0" if (t2_cold_nvme_spill_gib > 0 and model.kv_cache_quant in ("FP16", "BF16")) else model.kv_cache_quant
    llama_kv_flag = {"FP16": "f16", "BF16": "bf16", "Q8_0": "q8_0", "Q4_0": "q4_0"}[rec_kv_q]
    ubatch = 128 if model.profile == "quiet" else (256 if model.profile == "balanced" else 512)

    plan_payload: Dict[str, Any] = {
        "ok": True,
        "schema": "zeropx.sigma-ssd-tier.plan/v1",
        "model": asdict(model) | {"is_moe": is_moe},
        "host": asdict(host),
        "tiers_gib": {
            "T1_hot_system_ram_gib": round(t1_hot_ram_gib, 4),
            "T1_5_gpu_or_uma_offload_gib": round(t1_5_gpu_gib, 4),
            "T2_cold_nvme_ssd_spill_gib": round(t2_cold_nvme_spill_gib, 4),
            "model_weights_total_gib": round(est_weights_gib, 4),
            "active_weights_per_token_gib": round(active_weights_gib, 4),
            "kv_cache_gib": round(kv_cache_gib, 4),
            "compute_buffer_gib": round(compute_overhead_gib, 4),
            "usable_system_ram_budget_gib": round(usable_system_ram_gib, 4),
        },
        "performance_projection": {
            "deployment_regime": regime,
            "cold_ssd_read_gib_per_token": round(cold_ssd_read_per_token_gib, 4),
            "estimated_tokens_per_sec_range": [tok_s_low, tok_s_high],
            "uma_wddm_advisory": uma_advisory,
            "ssd_is_true_vram": False,
        },
        "runtime_recommendations": {
            "lm_studio_preset": {
                "use_mmap": True,
                "use_mlock": False,
                "gpu_offload_layers": gpu_layers,
                "max_layers": model.n_layers,
                "context_length": rec_ctx,
                "kv_cache_quantization": rec_kv_q,
                "eval_batch_size": ubatch,
            },
            "llama_cpp_cli_args": [
                "--mmap",
                "-ngl",
                str(gpu_layers),
                "-c",
                str(rec_ctx),
                "-ctk",
                llama_kv_flag,
                "-ctv",
                llama_kv_flag,
                "-ub",
                str(ubatch),
            ],
        },
    }
    digest = hashlib.sha256(
        json.dumps(plan_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    plan_payload["receipt_sha256"] = digest
    return plan_payload


def plan_from_gguf_file(
    gguf_path: str | Path,
    *,
    host: HostHardwareProfile | None = None,
    preset_id: str = "lg-gram-16gb-iris-xe",
    context_tokens: int = 8192,
    kv_cache_quant: str = "Q8_0",
    profile: str = "balanced",
) -> Dict[str, Any]:
    hdr = inspect_gguf_header(gguf_path, scan_tensors=True)
    target_host = host or HOST_PRESETS.get(preset_id)
    if target_host is None:
        raise ValueError(f"Unknown host preset {preset_id!r}; available: {sorted(HOST_PRESETS)}")
    spec = ModelWorkloadSpec(
        model_name=hdr["model_name"],
        architecture=hdr["architecture"],
        total_params_b=max(0.01, float(hdr["total_params_b"])),
        active_params_b=max(0.01, float(hdr["active_params_b"])),
        bits_per_weight=max(1.0, float(hdr["effective_bits_per_weight"])),
        n_layers=max(1, int(hdr["block_count"])),
        n_kv_heads=max(1, int(hdr["attention_head_count_kv"])),
        head_dim=max(8, int(hdr["head_dim"])),
        context_tokens=context_tokens,
        kv_cache_quant=kv_cache_quant,
        profile=profile,
        file_size_gib=float(hdr["file_size_gib"]),
    )
    plan = plan_llm_deployment(spec, target_host)
    plan["gguf_header"] = hdr
    return plan
