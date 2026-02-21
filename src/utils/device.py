"""
Device detection utility for OR-Symphony.

Automatically selects the best available compute device (CUDA GPU or CPU).
Used throughout the project to ensure models run on the best available hardware.

For ONNX Runtime:
  - Uses CUDAExecutionProvider if GPU available, else CPUExecutionProvider.

For llama-cpp-python:
  - Uses n_gpu_layers > 0 if GPU available, else 0 (CPU only).

For PyTorch (if ever needed):
  - Uses torch.device("cuda") if available, else torch.device("cpu").
"""

import os
import logging

logger = logging.getLogger(__name__)


def get_torch_device():
    """Get the best available PyTorch device.
    
    Returns:
        torch.device: CUDA device if available, otherwise CPU.
    """
    try:
        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"PyTorch device selected: {device}")
        return device
    except ImportError:
        logger.warning("PyTorch not installed. Returning 'cpu' as string.")
        return "cpu"


def get_onnx_providers():
    """Get the best available ONNX Runtime execution providers.
    
    Returns:
        list[str]: Ordered list of execution providers.
            CUDAExecutionProvider first if available, always includes CPUExecutionProvider.
    """
    try:
        import onnxruntime as ort
        available = ort.get_available_providers()
        
        if "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            logger.info("ONNX Runtime: Using CUDA + CPU providers")
        else:
            providers = ["CPUExecutionProvider"]
            logger.info("ONNX Runtime: Using CPU provider only")
        
        return providers
    except ImportError:
        logger.warning("ONNX Runtime not installed. Returning CPU provider.")
        return ["CPUExecutionProvider"]


def get_onnx_session_options(num_threads: int = None):
    """Get optimized ONNX Runtime session options.
    
    Args:
        num_threads: Number of intra-op threads. Defaults to min(4, cpu_count).
    
    Returns:
        ort.SessionOptions: Configured session options.
    """
    import onnxruntime as ort
    
    if num_threads is None:
        num_threads = min(4, os.cpu_count() or 2)
    
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3  # Warning level only
    
    logger.info(f"ONNX Session: intra_op_threads={num_threads}, optimization=ALL")
    return opts


def get_llama_gpu_layers():
    """Get the number of GPU layers for llama-cpp-python.
    
    Returns:
        int: Number of layers to offload to GPU. 0 = CPU only, -1 = all layers on GPU.
    """
    try:
        import torch
        if torch.cuda.is_available():
            logger.info("llama.cpp: GPU available — offloading all layers")
            return -1  # All layers on GPU
    except ImportError:
        pass
    
    logger.info("llama.cpp: No GPU — running on CPU only")
    return 0  # CPU only


def log_system_info():
    """Log system information for debugging and benchmarking."""
    import platform
    
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    
    # Check RAM
    try:
        import psutil
        mem = psutil.virtual_memory()
        info["total_ram_gb"] = round(mem.total / (1024**3), 1)
        info["available_ram_gb"] = round(mem.available / (1024**3), 1)
    except ImportError:
        info["ram"] = "psutil not installed — cannot detect"
    
    # Check GPU
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = round(
                torch.cuda.get_device_properties(0).total_mem / (1024**3), 1
            )
    except ImportError:
        info["cuda_available"] = False
    
    for key, value in info.items():
        logger.info(f"  {key}: {value}")
    
    return info


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("=== OR-Symphony: System Info ===")
    info = log_system_info()
    print(f"\nTorch device: {get_torch_device()}")
    print(f"ONNX providers: {get_onnx_providers()}")
    print(f"LLaMA GPU layers: {get_llama_gpu_layers()}")
