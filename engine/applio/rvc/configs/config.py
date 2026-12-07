import os
import subprocess
import sys

if sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import torch
import json
from copy import copy


def _mac_memory_gb() -> float:
    if sys.platform != "darwin":
        return 0.0
    for sc in ("/usr/sbin/sysctl", "sysctl"):
        try:
            raw = subprocess.check_output(
                [sc, "-n", "hw.memsize"], text=True, timeout=2
            ).strip()
            return int(raw) / (1024**3)
        except Exception:
            pass
    return 0.0


def mps_window_config(mem_gb: float = None):
    """Return (x_pad, x_query, x_center, x_max) scaled by Apple Silicon unified RAM.

    - <= 12 GB Macs (e.g. 8 GB M1/M2): small 10-14s windows keep 48 kHz HiFi-GAN
      Metal buffers around ~2 GB instead of >5 GB swap thrashing.
    - 12..32 GB Macs (16/24 GB): stock Applio MPS windows (30-32s).
    - >= 32 GB Macs (Pro/Max/Ultra): full CUDA-equivalent windows (38-41s).
    """
    if mem_gb is None:
        mem_gb = _mac_memory_gb()
    if 0 < mem_gb <= 12:
        return (1, 2, 10, 12)
    if mem_gb >= 32:
        return (1, 6, 38, 41)
    return (1, 5, 30, 32)

version_config_paths = [
    os.path.join("48000.json"),
    os.path.join("40000.json"),
    os.path.join("32000.json"),
    os.path.join("24000.json"),
]


def singleton(cls):
    instances = {}

    def get_instance(*args, **kwargs):
        if cls not in instances:
            instances[cls] = cls(*args, **kwargs)
        return instances[cls]

    return get_instance


@singleton
class Config:
    def __init__(self):
        self.device = (
            "cuda:0"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        self.gpu_name = (
            torch.cuda.get_device_name(int(self.device.split(":")[-1]))
            if self.device.startswith("cuda")
            else "Apple Silicon GPU (MPS)" if self.device == "mps" else None
        )
        self.json_config = self.load_config_json()
        self.gpu_mem = None
        self.x_pad, self.x_query, self.x_center, self.x_max = self.device_config()

    def load_config_json(self):
        configs = {}
        for config_file in version_config_paths:
            config_path = os.path.join(os.path.dirname(__file__), config_file)
            with open(config_path, "r", encoding="utf-8") as f:
                configs[config_file] = json.load(f)
        return configs

    def device_config(self):
        if self.device.startswith("cuda"):
            self.set_cuda_config()
        elif self.device != "mps":
            self.device = "cpu"

        # Configuration for 6GB GPU memory
        x_pad, x_query, x_center, x_max = (1, 6, 38, 41)
        if self.device == "mps":
            # Scale segment length by unified RAM: small windows on <=12 GB Macs
            # avoid Metal swap cliffs; >=32 GB Macs keep the full (1, 6, 38, 41) window.
            x_pad, x_query, x_center, x_max = mps_window_config()
        if self.gpu_mem is not None and self.gpu_mem <= 4:
            # Configuration for 5GB GPU memory
            x_pad, x_query, x_center, x_max = (1, 5, 30, 32)

        return x_pad, x_query, x_center, x_max

    def set_cuda_config(self):
        i_device = int(self.device.split(":")[-1])
        self.gpu_name = torch.cuda.get_device_name(i_device)
        self.gpu_mem = torch.cuda.get_device_properties(i_device).total_memory // (
            1024**3
        )
        if (
            getattr(torch.version, "hip", None) is not None
            or "AMD" in self.gpu_name.upper()
            or "RADEON" in self.gpu_name.upper()
            or self.gpu_name.endswith("[ZLUDA]")
        ):
            torch.backends.cudnn.enabled = False
            torch.backends.cudnn.benchmark = False
            try:
                torch.backends.cuda.enable_flash_sdp(False)
                torch.backends.cuda.enable_math_sdp(True)
                torch.backends.cuda.enable_mem_efficient_sdp(False)
            except Exception:
                pass
        try:
            from rvc.lib.tools.gpu_checker import check_torch_compatibility

            compat, msg, legacy = check_torch_compatibility()
            if legacy and not compat:
                print(
                    f"\n[!] WARNING: Incompatible PyTorch version for {self.gpu_name}."
                )
                print(f"[!] {msg}")
                print(
                    "[!] Run 'applio downgrade-torch' or 'python core.py downgrade-torch' to install PyTorch 2.7.1 (cu126) for older GPU support.\n"
                )
        except Exception:
            pass


def inference_config():
    """Keep per-session fallback choices separate from the shared config."""
    config = copy(Config())
    if config.device == "cpu" and torch.backends.mps.is_available():
        config.device = "mps"
        config.gpu_name = "Apple Silicon GPU (MPS)"
    return config


def max_vram_gpu(gpu):
    if torch.cuda.is_available():
        gpu_properties = torch.cuda.get_device_properties(gpu)
        total_memory_gb = round(gpu_properties.total_memory / 1024 / 1024 / 1024)
        return total_memory_gb
    else:
        return "8"


def get_gpu_info():
    ngpu = torch.cuda.device_count()
    gpu_infos = []
    if torch.cuda.is_available() or ngpu != 0:
        for i in range(ngpu):
            gpu_name = torch.cuda.get_device_name(i)
            mem = int(
                torch.cuda.get_device_properties(i).total_memory / 1024 / 1024 / 1024
                + 0.4
            )
            gpu_infos.append(f"{i}: {gpu_name} ({mem} GB)")
    elif torch.backends.mps.is_available():
        gpu_infos.append("0: Apple Silicon GPU (MPS)")
    if len(gpu_infos) > 0:
        gpu_info = "\n".join(gpu_infos)
    else:
        gpu_info = "Unfortunately, there is no compatible GPU available to support your training."
    return gpu_info


def get_number_of_gpus():
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        return "-".join(map(str, range(num_gpus)))
    elif torch.backends.mps.is_available():
        # Apple Silicon GPU via Metal Performance Shaders. train.py selects the
        # MPS device for any id other than "-", so report the single device id.
        return "0"
    else:
        return "-"
