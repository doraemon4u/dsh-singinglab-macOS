"""统一的计算后端与内存管理模块（深度模块）：
把 CUDA / Apple Silicon MPS / CPU 的设备选择、Whisper (CTranslate2) 参数、
MPS 回退判定和显存/统一内存回收收口在这里，避免各脚本重复硬编码 cuda。
"""

from __future__ import annotations

import gc
import os
import platform
import subprocess
import sys


def enable_mps_fallback() -> None:
    """在 import torch 之前开启 MPS 未实现算子的 CPU 自动回退。"""
    if sys.platform == "darwin":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def _mps_usable(torch_mod) -> bool:
    if not (hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available()):
        return False
    try:
        _ = torch_mod.zeros(1, device="mps").item()
        return True
    except Exception:
        return False


def torch_device() -> str:
    """返回当前最优 PyTorch 推理设备：cuda / mps / cpu。支持 SINGINGLAB_DEVICE 覆盖。"""
    enable_mps_fallback()
    import torch  # noqa: PLC0415

    forced = os.environ.get("SINGINGLAB_DEVICE", "").strip().lower()
    if forced in ("cpu", "mps") or forced.startswith("cuda"):
        if forced == "mps" and not _mps_usable(torch):
            return "cpu"
        if forced.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return forced
    if torch.cuda.is_available():
        return "cuda"
    if _mps_usable(torch):
        return "mps"
    return "cpu"


def _apple_chip_name() -> str:
    for sc in ("/usr/sbin/sysctl", "sysctl"):
        try:
            brand = subprocess.check_output([sc, "-n", "machdep.cpu.brand_string"], text=True, timeout=3).strip()
            if brand:
                return brand
        except Exception:
            pass
    return platform.machine() or "Apple Silicon"


def accelerator_info() -> dict:
    """返回自检与诊断所需的统一硬件信息。"""
    enable_mps_fallback()
    import torch  # noqa: PLC0415

    dev = torch_device()
    cuda_ok = dev.startswith("cuda")
    mps_ok = dev == "mps"
    if cuda_ok:
        name = torch.cuda.get_device_name(0)
    elif mps_ok:
        name = f"{_apple_chip_name()} (MPS)"
    else:
        name = None
    return {
        "torch": torch.__version__,
        "backend": "cuda" if cuda_ok else ("mps" if mps_ok else "cpu"),
        "cuda": cuda_ok,
        "mps": mps_ok,
        "device": name,
    }


def whisper_options() -> dict:
    """faster-whisper (CTranslate2) 推理参数：
    - NVIDIA CUDA: device="cuda", compute_type="float16"
    - macOS Apple Silicon / 无 N 卡 CPU: CTranslate2 不支持 MPS，用 CPU + int8（ARM64 自动走 Accelerate/NEON）
      显式指定 cpu_threads，避免被 OMP_NUM_THREADS=1 拖成单核，同时留出余量不卡前台。
    """
    forced = os.environ.get("SINGINGLAB_DEVICE", "").strip().lower()
    if forced != "cpu":
        try:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                return {"device": "cuda", "compute_type": "float16"}
        except Exception:
            pass
    cores = os.cpu_count() or 4
    threads = min(8, max(2, cores // 2))
    return {"device": "cpu", "compute_type": "int8", "cpu_threads": threads}


def is_mps_error(err: BaseException) -> bool:
    msg = str(err).lower()
    return any(
        marker in msg
        for marker in ("mps", "metal", "coreml", "placeholder storage has not been allocated")
    )


def empty_cache() -> None:
    """释放 Python 垃圾与 CUDA / MPS 显存缓存（对 8 GB 统一内存 Mac 尤为重要）。"""
    gc.collect()
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass
