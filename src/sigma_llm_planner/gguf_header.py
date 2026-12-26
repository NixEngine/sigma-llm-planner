"""Zero-copy binary GGUF v2/v3 header & tensor-table inspector (stdlib-only, fail-closed)."""

from __future__ import annotations

import hashlib
import math
import struct
import time
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Tuple

GGUF_MAGIC = b"GGUF"
SUPPORTED_GGUF_VERSIONS = {2, 3}
MAX_KV_COUNT = 65_536
MAX_TENSOR_COUNT = 262_144
MAX_STRING_BYTES = 64 * 1024 * 1024  # 64 MiB defensive cap against crafted lengths
MAX_ARRAY_PREVIEW = 64
MAX_DIMS = 8

GGUF_VAL_TYPES: Dict[int, str] = {
    0: "UINT8",
    1: "INT8",
    2: "UINT16",
    3: "INT16",
    4: "UINT32",
    5: "INT32",
    6: "FLOAT32",
    7: "BOOL",
    8: "STRING",
    9: "ARRAY",
    10: "UINT64",
    11: "INT64",
    12: "FLOAT64",
}

# Approximate bits-per-weight and human name by GGML tensor type ID
GGML_TENSOR_TYPES: Dict[int, Tuple[str, float]] = {
    0: ("F32", 32.0),
    1: ("F16", 16.0),
    2: ("Q4_0", 4.50),
    3: ("Q4_1", 5.00),
    6: ("Q5_0", 5.50),
    7: ("Q5_1", 6.00),
    8: ("Q8_0", 8.50),
    9: ("Q8_1", 9.00),
    10: ("Q2_K", 2.63),
    11: ("Q3_K", 3.44),
    12: ("Q4_K", 4.58),
    13: ("Q5_K", 5.54),
    14: ("Q6_K", 6.56),
    15: ("Q8_K", 8.50),
    16: ("IQ2_XXS", 2.06),
    17: ("IQ2_XS", 2.31),
    18: ("IQ3_XXS", 3.06),
    19: ("IQ1_S", 1.56),
    20: ("IQ4_NL", 4.50),
    21: ("IQ3_S", 3.44),
    22: ("IQ2_S", 2.50),
    23: ("IQ4_XS", 4.25),
    24: ("I8", 8.0),
    25: ("I16", 16.0),
    26: ("I32", 32.0),
    27: ("I64", 64.0),
    28: ("F64", 64.0),
    29: ("IQ1_M", 1.75),
    30: ("BF16", 16.0),
    31: ("IQ4_NL_4_4", 4.50),
    32: ("IQ4_NL_4_8", 4.50),
    33: ("IQ4_NL_8_8", 4.50),
    34: ("TQ1_0", 1.6875),
    35: ("TQ2_0", 2.0625),
    39: ("MXFP4", 4.25),
}

SCALAR_STRUCT_CODES: Dict[int, str] = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "B",
    10: "Q",
    11: "q",
    12: "d",
}

SCALAR_SIZES: Dict[int, int] = {
    0: 1,
    1: 1,
    2: 2,
    3: 2,
    4: 4,
    5: 4,
    6: 4,
    7: 1,
    10: 8,
    11: 8,
    12: 8,
}


class GGUFHeaderError(ValueError):
    """Raised when a GGUF binary header is malformed, truncated, or exceeds safety bounds."""


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    if n < 0:
        raise GGUFHeaderError(f"Negative read size requested: {n}")
    buf = fh.read(n)
    if len(buf) != n:
        raise GGUFHeaderError(f"Truncated GGUF stream: expected {n} bytes, got {len(buf)}")
    return buf


def _read_u32(fh: BinaryIO) -> int:
    return int(struct.unpack("<I", _read_exact(fh, 4))[0])


def _read_u64(fh: BinaryIO) -> int:
    return int(struct.unpack("<Q", _read_exact(fh, 8))[0])


def _read_str(fh: BinaryIO, max_bytes: int = MAX_STRING_BYTES) -> str:
    ln = _read_u64(fh)
    if ln > max_bytes:
        raise GGUFHeaderError(f"GGUF string length {ln} exceeds safety bound {max_bytes}")
    return _read_exact(fh, ln).decode("utf-8", "replace")


def _read_scalar(fh: BinaryIO, val_type: int) -> Any:
    if val_type == 0:
        return int(struct.unpack("<B", _read_exact(fh, 1))[0])
    if val_type == 1:
        return int(struct.unpack("<b", _read_exact(fh, 1))[0])
    if val_type == 2:
        return int(struct.unpack("<H", _read_exact(fh, 2))[0])
    if val_type == 3:
        return int(struct.unpack("<h", _read_exact(fh, 2))[0])
    if val_type == 4:
        return _read_u32(fh)
    if val_type == 5:
        return int(struct.unpack("<i", _read_exact(fh, 4))[0])
    if val_type == 6:
        val = float(struct.unpack("<f", _read_exact(fh, 4))[0])
        if not math.isfinite(val):
            raise GGUFHeaderError("Non-finite FLOAT32 in GGUF metadata")
        return val
    if val_type == 7:
        raw_b = _read_exact(fh, 1)[0]
        if raw_b not in (0, 1):
            raise GGUFHeaderError(f"Invalid GGUF BOOL byte: {raw_b}")
        return bool(raw_b)
    if val_type == 8:
        return _read_str(fh)
    if val_type == 10:
        return _read_u64(fh)
    if val_type == 11:
        return int(struct.unpack("<q", _read_exact(fh, 8))[0])
    if val_type == 12:
        val = float(struct.unpack("<d", _read_exact(fh, 8))[0])
        if not math.isfinite(val):
            raise GGUFHeaderError("Non-finite FLOAT64 in GGUF metadata")
        return val
    raise GGUFHeaderError(f"Unsupported GGUF metadata value type: {val_type}")


def _read_value(fh: BinaryIO, val_type: int, depth: int = 0) -> Any:
    if depth > 2:
        raise GGUFHeaderError("Nested GGUF ARRAY depth > 2 rejected")
    if val_type != 9:
        return _read_scalar(fh, val_type)

    elem_type = _read_u32(fh)
    count = _read_u64(fh)
    if elem_type not in GGUF_VAL_TYPES:
        raise GGUFHeaderError(f"Unsupported GGUF ARRAY element type: {elem_type}")
    if count > 10_000_000:
        raise GGUFHeaderError(f"GGUF ARRAY length {count} exceeds safety bound")

    # Fast-validate & summarize large arrays (>64 elements) without losing per-layer integer maxima
    if count <= MAX_ARRAY_PREVIEW:
        return [_read_value(fh, elem_type, depth + 1) for _ in range(count)]

    if elem_type in SCALAR_SIZES:
        total_bytes = count * SCALAR_SIZES[elem_type]
        if total_bytes > 256 * 1024 * 1024:
            raise GGUFHeaderError(f"GGUF scalar array byte size {total_bytes} exceeds safety bound")
        raw_arr = _read_exact(fh, total_bytes)
        code = SCALAR_STRUCT_CODES[elem_type]
        if elem_type == 7:
            bad_bool = raw_arr.translate(None, b"\x00\x01")
            if bad_bool:
                raise GGUFHeaderError(f"Invalid GGUF BOOL byte in array: {bad_bool[0]}")
            preview_vals: List[Any] = [bool(b) for b in raw_arr[:8]]
            return {"_array_count": count, "_element_type": "BOOL", "_preview": preview_vals}
        vals = struct.unpack(f"<{count}{code}", raw_arr)
        if elem_type in (6, 12):
            if not all(math.isfinite(v) for v in vals):
                raise GGUFHeaderError("Non-finite float in GGUF metadata array")
            return {"_array_count": count, "_element_type": GGUF_VAL_TYPES[elem_type], "_preview": list(vals[:8])}
        pos_vals = [v for v in vals if v > 0]
        return {
            "_array_count": count,
            "_element_type": GGUF_VAL_TYPES[elem_type],
            "_max_positive_int": max(pos_vals) if pos_vals else 0,
            "_positive_count": len(pos_vals),
            "_preview": list(vals[:8]),
        }

    if elem_type == 8:
        preview_strs = [_read_str(fh) for _ in range(8)]
        for _ in range(count - 8):
            ln = _read_u64(fh)
            if ln > MAX_STRING_BYTES:
                raise GGUFHeaderError(f"GGUF string length {ln} exceeds safety bound {MAX_STRING_BYTES}")
            if ln > 0:
                _read_exact(fh, ln)
        return {"_array_count": count, "_element_type": "STRING", "_preview": preview_strs}

    preview = [_read_value(fh, elem_type, depth + 1) for _ in range(8)]
    for _ in range(count - 8):
        _read_value(fh, elem_type, depth + 1)
    return {"_array_count": count, "_element_type": GGUF_VAL_TYPES[elem_type], "_preview": preview}


def inspect_gguf_header(path: str | Path, *, scan_tensors: bool = True) -> Dict[str, Any]:
    """
    Parse a binary GGUF v2/v3 header and tensor index without reading weight payloads.
    """
    t0 = time.perf_counter()
    fp = Path(path)
    if not fp.is_file():
        raise FileNotFoundError(f"GGUF file not found: {fp}")
    file_size = fp.stat().st_size
    if file_size < 24:
        raise GGUFHeaderError(f"File too small to be a valid GGUF header ({file_size} bytes)")

    kv: Dict[str, Any] = {}
    tensor_type_params: Dict[str, int] = {}
    total_params = 0

    with fp.open("rb") as fh:
        prefix_bytes = fh.read(min(file_size, 65536))
        header_prefix_sha256 = hashlib.sha256(prefix_bytes).hexdigest()
        fh.seek(0, 0)

        magic = _read_exact(fh, 4)
        if magic != GGUF_MAGIC:
            raise GGUFHeaderError(f"Invalid GGUF magic bytes: {magic!r}")
        version = _read_u32(fh)
        if version not in SUPPORTED_GGUF_VERSIONS:
            raise GGUFHeaderError(f"Unsupported GGUF version: {version} (expected 2 or 3)")

        tensor_count = _read_u64(fh)
        kv_count = _read_u64(fh)
        if tensor_count > MAX_TENSOR_COUNT:
            raise GGUFHeaderError(f"GGUF tensor_count {tensor_count} exceeds safety bound {MAX_TENSOR_COUNT}")
        if kv_count > MAX_KV_COUNT:
            raise GGUFHeaderError(f"GGUF kv_count {kv_count} exceeds safety bound {MAX_KV_COUNT}")

        for _ in range(kv_count):
            key = _read_str(fh, max_bytes=4096)
            if not key:
                raise GGUFHeaderError("Empty metadata key in GGUF KV section")
            vtype = _read_u32(fh)
            if vtype not in GGUF_VAL_TYPES:
                raise GGUFHeaderError(f"Unknown GGUF value type {vtype} for key {key!r}")
            kv[key] = _read_value(fh, vtype, depth=0)

        if scan_tensors and tensor_count > 0:
            for _ in range(tensor_count):
                _t_name = _read_str(fh, max_bytes=2048)
                n_dims = _read_u32(fh)
                if n_dims == 0 or n_dims > MAX_DIMS:
                    raise GGUFHeaderError(f"Invalid tensor rank n_dims={n_dims}")
                numel = 1
                for _d in range(n_dims):
                    dim = _read_u64(fh)
                    if dim == 0 or dim > (1 << 40):
                        raise GGUFHeaderError(f"Invalid tensor dimension {dim}")
                    numel *= dim
                ggml_type = _read_u32(fh)
                _offset = _read_u64(fh)
                t_label, _bpw = GGML_TENSOR_TYPES.get(ggml_type, (f"TYPE_{ggml_type}", 8.0))
                tensor_type_params[t_label] = tensor_type_params.get(t_label, 0) + numel
                total_params += numel

        header_end_offset = fh.tell()

    arch = str(kv.get("general.architecture", "llama")).strip() or "llama"

    def _arch_int(suffix: str, default: int) -> int:
        val = kv.get(f"{arch}.{suffix}")
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
        if isinstance(val, list) and val:
            pos = [x for x in val if isinstance(x, int) and not isinstance(x, bool) and x > 0]
            return max(pos) if pos else default
        if isinstance(val, dict) and "_max_positive_int" in val:
            mx = int(val["_max_positive_int"])
            return mx if mx > 0 else default
        return default

    n_layers = _arch_int("block_count", 32)
    embd = _arch_int("embedding_length", 4096)
    n_heads = _arch_int("attention.head_count", 32)
    n_kv_heads = _arch_int("attention.head_count_kv", n_heads)
    key_len = _arch_int("attention.key_length", max(32, embd // max(1, n_heads)))
    ctx_train = _arch_int("context_length", 4096)
    expert_count = _arch_int("expert_count", 0)
    expert_used = _arch_int("expert_used_count", 0)
    is_moe = expert_count > 1 and 0 < expert_used <= expert_count

    if total_params > 0:
        weighted_bits = 0.0
        dominant_quant = "UNKNOWN"
        dominant_count = -1
        for t_label, p_cnt in tensor_type_params.items():
            bpw = next((b for name, b in GGML_TENSOR_TYPES.values() if name == t_label), 8.0)
            weighted_bits += bpw * p_cnt
            if p_cnt > dominant_count and t_label not in ("F32",):
                dominant_count = p_cnt
                dominant_quant = t_label
        if dominant_quant == "UNKNOWN" and tensor_type_params:
            dominant_quant = max(tensor_type_params.items(), key=lambda kvp: kvp[1])[0]
        avg_bpw = weighted_bits / float(total_params)
    else:
        dominant_quant = "Q4_K"
        avg_bpw = 4.65
        total_params = max(100_000_000, int((file_size * 8.0) / avg_bpw))

    params_b = total_params / 1e9
    if is_moe:
        shared_ratio = 0.12
        active_ratio = min(1.0, shared_ratio + (1.0 - shared_ratio) * (expert_used / float(expert_count)))
        active_params_b = params_b * active_ratio
    else:
        active_params_b = params_b

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ok": True,
        "filename": fp.name,
        "file_size_bytes": file_size,
        "file_size_gib": round(file_size / (1024.0 ** 3), 4),
        "header_bytes_parsed": header_end_offset,
        "header_prefix_sha256": header_prefix_sha256,
        "gguf_version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "model_name": str(kv.get("general.name", fp.stem)),
        "architecture": arch,
        "dominant_quantization": dominant_quant,
        "effective_bits_per_weight": round(avg_bpw, 3),
        "total_parameters": total_params,
        "total_params_b": round(params_b, 4),
        "active_params_b": round(active_params_b, 4),
        "is_moe": is_moe,
        "expert_count": expert_count,
        "expert_used_count": expert_used,
        "block_count": n_layers,
        "embedding_length": embd,
        "attention_head_count": n_heads,
        "attention_head_count_kv": n_kv_heads,
        "head_dim": key_len,
        "trained_context_length": ctx_train,
        "tensor_quant_histogram": tensor_type_params,
        "parse_latency_ms": round(dt_ms, 3),
    }
