import os
import platform
import sys
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version

from .config import HardwareProfile


def detect_hardware() -> dict[str, object]:
    profile = HardwareProfile()
    result = asdict(profile)
    result["os_name"] = platform.system()
    result["os_release"] = platform.release()
    result["os_version"] = platform.version()
    result["platform"] = platform.platform()
    result["cpu_vendor_model"] = platform.processor() or "unknown"
    result["logical_processors"] = os.cpu_count() or 1
    
    # psutil detailed metrics if available
    try:
        import psutil
        result["physical_cores"] = psutil.cpu_count(logical=False) or result["logical_processors"]
        vm = psutil.virtual_memory()
        result["total_ram_mb"] = round(vm.total / (1024 * 1024), 2)
        result["available_ram_mb"] = round(vm.available / (1024 * 1024), 2)
        proc = psutil.Process()
        result["process_rss_mb"] = round(proc.memory_info().rss / (1024 * 1024), 2)
    except Exception:
        result["physical_cores"] = None
        result["total_ram_mb"] = result.get("ram_mb")
        result["available_ram_mb"] = None
        result["process_rss_mb"] = None

    # Track package versions strictly
    result["python_version"] = sys.version.split()[0]
    result["pytorch_version"] = _version("torch")
    result["transformers_version"] = _version("transformers")
    result["datasets_version"] = _version("datasets")
    result["openvino_version"] = _version("openvino")
    result["nncf_version"] = _version("nncf")
    result["langgraph_version"] = _version("langgraph")
    result["groq_version"] = _version("groq")

    return result


def get_process_memory_mb() -> float | None:
    """Return the current process RSS in MB if psutil is available."""
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return None


def _version(module_name: str) -> str | None:
    try:
        return version(module_name)
    except PackageNotFoundError:
        return None
