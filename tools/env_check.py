"""Environment check, env doc §3.4 step 1 (GPT runs it on the server and sends the output to the user).

    python tools/env_check.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys


def main():
    import cv2
    import numpy
    import ot
    import sklearn  # noqa: F401
    import torch
    import torchvision

    import clip

    print("python", sys.version.split()[0])
    print("torch", torch.__version__, "tv", torchvision.__version__, "cuda", torch.version.cuda,
          "cudnn", torch.backends.cudnn.version())
    print("numpy", numpy.__version__, "POT", ot.__version__, "cv2", cv2.__version__)
    for i in range(torch.cuda.device_count()):
        print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i), "(expect (8, 9))")
    print("tokenize", clip.tokenize(["a photo of action about pour"]).shape)
    torch.jit.load(os.environ["CLIP_VIT_B16_PATH"], map_location="cpu")
    print("clip file ok")
    for cmd in (["nvidia-smi"], ["ldd", "--version"], ["df", "-h", os.environ.get("DATA", "/"), "/dev/shm"],
                ["df", "-i", os.environ.get("DATA", "/")], ["nproc"], ["free", "-g"]):
        if shutil.which(cmd[0]):
            r = subprocess.run(cmd, capture_output=True, text=True)
            print(f"$ {' '.join(cmd)}\n{(r.stdout or r.stderr).strip()[:3000]}")
    try:
        import resource

        print("ulimit -n", resource.getrlimit(resource.RLIMIT_NOFILE))
    except ImportError:
        pass
    for t in ("ffmpeg", "ffprobe", "bsdtar", "unrar", "tmux"):
        print(f"{t}: {shutil.which(t)}")


if __name__ == "__main__":
    main()
