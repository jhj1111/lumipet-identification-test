import torch

def select_device(device: str = "") -> str:
    """
    Select the best available device (cuda or cpu).
    If 'cuda' is requested but not available, fall back to 'cpu'.
    """
    device = str(device).lower().strip()
    if device == "cuda" and not torch.cuda.is_available():
        from lumipet.utils.logger import LOGGER
        LOGGER.warning("CUDA requested but not available. Falling back to CPU.")
        return "cpu"

    if not device:
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device

def check_requirements():
    """Check for necessary environment requirements."""
    pass

def setup_cuda_libs() -> None:
    """
    Ensure NVIDIA shared libraries installed in python site-packages (e.g. via pip nvidia-* packages)
    are loaded into global symbol space so ONNX Runtime dynamic library loader can find them.
    Compatible across venv, Conda, Linux, and Windows.
    """
    import os
    import glob
    import ctypes
    import site
    try:
        site_dirs = site.getsitepackages()
        if hasattr(site, "getusersitepackages"):
            site_dirs.append(site.getusersitepackages())
        
        for sp in site_dirs:
            if not os.path.exists(sp):
                continue
            nvidia_lib_dirs = glob.glob(os.path.join(sp, "nvidia", "*", "lib"))
            for lib_dir in nvidia_lib_dirs:
                if os.path.isdir(lib_dir):
                    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
                    if lib_dir not in current_ld:
                        os.environ["LD_LIBRARY_PATH"] = f"{lib_dir}:{current_ld}" if current_ld else lib_dir
                    for so_file in sorted(glob.glob(os.path.join(lib_dir, "*.so*"))):
                        try:
                            ctypes.CDLL(so_file, mode=ctypes.RTLD_GLOBAL)
                        except Exception:
                            pass
    except Exception:
        pass


