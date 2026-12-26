"""What the card's runtime keeps of the memory a program has freed (README.md).

    python runtime_cache.py            (the ROCm venv's, HIP_VISIBLE_DEVICES=1; with and without GPU_RESOURCE_CACHE_SIZE=64)

Allocates 512 MB through torch in 16 pieces, frees them, gives torch's cache back, and reads Windows' count of what the
process holds after each. No kernel runs, so it may run beside the training: it holds the 512 MB for about a second.
"""
import json
import os
import sys
import time
from pathlib import Path

import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.gpu_yield import card_adapter, gpu_memory  # noqa: E402


def held() -> int:
    """MB of the card this process holds, by Windows' count."""
    time.sleep(0.3)
    adapters, by_process = gpu_memory()
    return round(by_process.get((card_adapter(adapters), os.getpid()), 0.0))


if __name__ == "__main__":
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.empty(1, device="cuda")
    out = {"limit": os.environ.get("GPU_RESOURCE_CACHE_SIZE", "the runtime's own"), "at_start": held()}
    pieces = [torch.empty(32 << 20, dtype=torch.uint8, device="cuda") for _ in range(16)]
    out["with_512_mb"] = held()
    del pieces
    torch.cuda.empty_cache()
    out.update(freed=held(), torch_holds=torch.cuda.memory_reserved() >> 20)
    print(json.dumps(out))
