"""One explicit local CUDA backend; fail rather than silently fall back to CPU."""
import os
import platform
import subprocess
import numpy as np
import torch
from support import CONFIG


def setup():
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
    assert torch.cuda.is_available(), 'Local CUDA is unavailable; do not silently run CPU.'
    torch.set_num_threads(CONFIG['threads'])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_device(CONFIG['device'])
    info = torch.cuda.get_device_properties(0)
    return dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
        device=CONFIG['device'], cuda_used=True, cuda_runtime=torch.version.cuda,
        gpu_name=info.name, gpu_memory_bytes=info.total_memory,
        driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip(),
        threads=CONFIG['threads'], deterministic_algorithms=True, tf32=False, mixed_precision=False,
        cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'])
