"""SIGMA-SSD-TIER GGUF & MoE Memory/NVMe Cold-Tier Capacity Planner & MCP Server."""

from .gguf_header import GGUFHeaderError, inspect_gguf_header
from .mcp_server import handle_mcp_request
from .planner import (
    HOST_PRESETS,
    HostHardwareProfile,
    ModelWorkloadSpec,
    plan_llm_deployment,
    plan_from_gguf_file,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "GGUFHeaderError",
    "HOST_PRESETS",
    "HostHardwareProfile",
    "ModelWorkloadSpec",
    "handle_mcp_request",
    "inspect_gguf_header",
    "plan_from_gguf_file",
    "plan_llm_deployment",
]
