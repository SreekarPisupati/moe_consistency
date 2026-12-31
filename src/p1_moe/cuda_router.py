"""CUDA extension loader and dispatch for the invariant MoE router."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Optional

import torch

from p1_moe.invariant_router import invariant_route, ordered_topk_softmax

_EXT = None
_EXT_TRIED = False


def _ensure_msvc_in_path() -> None:
    """Find MSVC on Windows when a Developer Command Prompt was not used."""
    scripts_dir = str(Path(sys.executable).parent)
    if scripts_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = scripts_dir + os.pathsep + os.environ.get("PATH", "")
    if os.name != "nt" or shutil.which("cl.exe"):
        return
    candidates = [
        r"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Tools\MSVC\14.29.30133\bin\Hostx64\x64",
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.40.33807\bin\Hostx64\x64",
    ]
    for path in candidates:
        if Path(path).is_dir():
            os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")
            return


def load_router_extension(verbose: bool = False) -> Optional[object]:
    """JIT-build and cache the CUDA router extension (requires CUDA + nvcc + host compiler)."""
    global _EXT, _EXT_TRIED
    if _EXT is not None:
        return _EXT
    if _EXT_TRIED or not torch.cuda.is_available():
        return None
    _EXT_TRIED = True

    _ensure_msvc_in_path()
    from torch.utils.cpp_extension import load

    csrc_dir = Path(__file__).resolve().parents[2] / "csrc"
    build_dir = csrc_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    _EXT = load(
        name="p1_invariant_router_cuda",
        sources=[str(csrc_dir / "bindings.cpp"), str(csrc_dir / "invariant_router.cu")],
        extra_cuda_cflags=["-O3", "-lineinfo"],
        extra_cflags=["-O3"],
        build_directory=str(build_dir),
        verbose=verbose,
    )
    return _EXT


def _validate_route_inputs(
    logits: torch.Tensor, bias: torch.Tensor, k: int, mode: str, num_valid_rows: int | None
) -> int:
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [B, E], got shape {tuple(logits.shape)}")
    if mode not in ("sigmoid", "softmax"):
        raise ValueError(f"Unknown routing mode: {mode!r}")
    total_rows, num_experts = logits.shape
    if not (1 <= k <= num_experts):
        raise ValueError(f"k ({k}) must be in [1, {num_experts}]")
    valid = total_rows if num_valid_rows is None else int(num_valid_rows)
    if not (0 <= valid <= total_rows):
        raise ValueError(f"num_valid_rows ({valid}) must be in [0, {total_rows}]")
    if mode == "sigmoid" and tuple(bias.shape) != (num_experts,):
        raise ValueError(f"Expected bias shape ({num_experts},), got {tuple(bias.shape)}")
    return valid


def route_cuda(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    k: int,
    mode: str = "sigmoid",
    num_valid_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route on CUDA with the deterministic per-row CUDA kernel.

    Args:
        logits: [B, E] BF16/FP16/FP32 CUDA tensor. Treated as a flat buffer where
            rows >= num_valid_rows may contain arbitrary garbage.
        bias: [E] FP32 correction bias for sigmoid mode; ignored/optional for softmax.
        k: experts per token.
        mode: "sigmoid" (DeepSeek/FlashInfer-style) or "softmax" (ordered top-k
            selected-logit softmax contract used by Invariant-kernel).
        num_valid_rows: prefix of rows to compute. Tail rows stay zero.
    """
    if not logits.is_cuda:
        raise ValueError("route_cuda requires CUDA logits")
    if mode not in ("sigmoid", "softmax"):
        raise ValueError(f"Unknown routing mode: {mode!r}")
    dummy_bias = torch.empty(0, dtype=torch.float32, device=logits.device)
    if mode == "sigmoid":
        if bias is None:
            raise ValueError("sigmoid mode requires a correction bias")
        bias_t = bias.to(device=logits.device, dtype=torch.float32).contiguous()
    else:
        bias_t = dummy_bias
    valid = _validate_route_inputs(logits, bias if bias is not None else torch.empty(logits.shape[1]), k, mode, num_valid_rows)
    ext = load_router_extension()
    if ext is None:
        raise RuntimeError("CUDA router extension unavailable")
    logits_c = logits.contiguous()
    return ext.invariant_route_cuda(logits_c, bias_t, int(k), mode == "softmax", valid)


def route_cuda_out(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    out_idx: torch.Tensor,
    out_w: torch.Tensor,
    k: int,
    mode: str = "sigmoid",
    num_valid_rows: int | None = None,
) -> None:
    """CUDA routing into caller-owned output buffers (avoids per-call allocation)."""
    if not logits.is_cuda:
        raise ValueError("route_cuda_out requires CUDA logits")
    if mode not in ("sigmoid", "softmax"):
        raise ValueError(f"Unknown routing mode: {mode!r}")
    valid = logits.shape[0] if num_valid_rows is None else int(num_valid_rows)
    if not (0 <= valid <= logits.shape[0]):
        raise ValueError(f"num_valid_rows ({valid}) out of range")
    if mode == "sigmoid":
        if bias is None:
            raise ValueError("sigmoid mode requires a correction bias")
        bias_t = bias.to(device=logits.device, dtype=torch.float32).contiguous()
    else:
        bias_t = torch.empty(0, dtype=torch.float32, device=logits.device)
    ext = load_router_extension()
    if ext is None:
        raise RuntimeError("CUDA router extension unavailable")
    ext.invariant_route_cuda_out(
        logits.contiguous(), bias_t, out_idx, out_w, int(k), mode == "softmax", valid
    )



def route(
    logits: torch.Tensor,
    bias: torch.Tensor | None = None,
    k: int = 8,
    mode: str = "sigmoid",
    num_valid_rows: int | None = None,
    backend: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route with an explicit or automatic backend ("cuda", "reference", "auto")."""
    if backend == "cuda" or (backend == "auto" and logits.is_cuda and load_router_extension() is not None):
        return route_cuda(logits, bias, k, mode=mode, num_valid_rows=num_valid_rows)
    if backend not in ("auto", "reference"):
        raise ValueError(f"Unknown backend: {backend!r}")
    if mode == "softmax":
        return ordered_topk_softmax(logits, k, num_valid_rows=num_valid_rows)
    if bias is None:
        raise ValueError("sigmoid reference routing requires a correction bias")
    return invariant_route(logits, bias, k, num_valid_rows=num_valid_rows)
