# `sigma-llm-planner` v1.0.0 — SIGMA-SSD-TIER GGUF & MoE Capacity Planner + MCP Server

Zero-dependency binary GGUF v2/v3 header inspector, **T0/T1/T1.5/T2 UMA & NVMe cold-tier memory planner**, and **MCP 2025-11-25 `stdio` server** engineered from the `SIGMA-SSD-TIER` architecture.

## Key Capabilities
- **Zero-Copy Binary GGUF v2/v3 Header Inspection**: Parses architecture, layers, attention/KV heads, MoE expert counts, tensor parameter totals, and quantization family in milliseconds without loading multi-GB weight tensors.
- **Honest UMA vs. Discrete VRAM Modeling**: Prevents Windows WDDM unified-memory thrashing on Intel Iris Xe / AMD APU / Apple UMA hosts while computing optimal `-ngl` layer offload for discrete GPUs.
- **Dense vs. MoE NVMe Cold-Tier Streaming Physics**: Distinguishes per-token hot active working set of Mixture-of-Experts models from dense LLMs, projects KV-cache quantization savings (`FP16` vs `Q8_0` vs `Q4_0`), and emits ready-to-use **LM Studio** & **`llama.cpp`** configurations (`quiet`, `balanced`, `sprint`).
- **Native MCP 2025-11-25 Server**: Exposes `sigma_inspect_gguf_header`, `sigma_plan_ssd_tier`, and `sigma_list_host_presets` to Claude Desktop, Cursor, and Google Antigravity.

## Quickstart
```bash
pip install .
sigma-llm-planner --self-test
sigma-llm-planner --gguf model.gguf --preset lg-gram-16gb-iris-xe --context 8192 --kv-quant Q8_0
sigma-llm-planner-mcp
```

mcp-name: io.github.nixengine/sigma-llm-planner
