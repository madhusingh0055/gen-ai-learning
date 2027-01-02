"""Hardware, OS, RAM, GPU, CUDA, MPS & ML library detection (never assumes CUDA)."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import platform
import shutil
import sys
from typing import Any

from pydantic import BaseModel, Field


class HardwareReport(BaseModel):
    os: str
    python_version: str
    cpu_count: int
    ram_total_gb: float | None = None
    ram_available_gb: float | None = None
    nvidia_smi_path: str | None = None
    cuda_available: bool = False
    gpu_name: str | None = None
    gpu_vram_gb: float | None = None
    mps_available: bool = False
    recommended_path: str = "cpu_tiny_baseline"
    qlora_supported: bool = False
    qlora_reason: str = ""
    installed_packages: dict[str, bool] = Field(default_factory=dict)


def _windows_ram_gb() -> tuple[float | None, float | None]:
    if platform.system() != "Windows":
        return None, None
    try:
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        ms = _MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(ms)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return round(ms.ullTotalPhys / (1024**3), 2), round(ms.ullAvailPhys / (1024**3), 2)
    except Exception:
        pass
    return None, None


def detect_hardware() -> HardwareReport:
    pkgs = {
        name: importlib.util.find_spec(name) is not None
        for name in (
            "torch",
            "transformers",
            "datasets",
            "tokenizers",
            "peft",
            "trl",
            "accelerate",
            "safetensors",
            "bitsandbytes",
            "sklearn",
        )
    }
    ram_total, ram_avail = _windows_ram_gb()
    nvidia_smi = shutil.which("nvidia-smi")
    cuda_ok = False
    mps_ok = False
    gpu_name = None
    gpu_vram_gb = None

    if pkgs["torch"]:
        try:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
            if cuda_ok:
                gpu_name = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                gpu_vram_gb = round(props.total_memory / (1024**3), 2)
            mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
            mps_ok = bool(mps_backend and mps_backend.is_available())
        except Exception:
            pass

    if cuda_ok and pkgs["bitsandbytes"] and pkgs["peft"] and pkgs["trl"] and pkgs["transformers"]:
        qlora_ok = True
        qlora_reason = "CUDA GPU and PEFT/TRL/bitsandbytes detected."
        rec = "cuda_gpu_qlora"
    elif cuda_ok:
        qlora_ok = False
        qlora_reason = "CUDA detected, but bitsandbytes/peft/trl/transformers are not all installed."
        rec = "cuda_gpu_lora_after_install"
    elif mps_ok:
        qlora_ok = False
        qlora_reason = "Apple MPS does not support bitsandbytes NF4 QLoRA; use LoRA/FP16 instead."
        rec = "mps_lora"
    else:
        qlora_ok = False
        qlora_reason = (
            "No CUDA GPU detected (CPU-only environment) and bitsandbytes/torch are unavailable. "
            "Use the CPU-compatible educational path or run GPU training on a CUDA host."
        )
        rec = "cpu_tiny_baseline"

    return HardwareReport(
        os=platform.platform(),
        python_version=sys.version.split()[0],
        cpu_count=os.cpu_count() or 1,
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        nvidia_smi_path=nvidia_smi,
        cuda_available=cuda_ok,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        mps_available=mps_ok,
        recommended_path=rec,
        qlora_supported=qlora_ok,
        qlora_reason=qlora_reason,
        installed_packages=pkgs,
    )


if __name__ == "__main__":
    print(json.dumps(detect_hardware().model_dump(), indent=2))
