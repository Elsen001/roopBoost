import launch
import os
import pkg_resources
import sys
from tqdm import tqdm
import urllib.request

req_file = os.path.join(os.path.dirname(os.path.realpath(__file__)), "requirements.txt")

models_dir = os.path.abspath("models/roop")
model_url = "https://github.com/dream80/roop_colab/releases/download/v0.0.1/inswapper_128.onnx"
model_name = os.path.basename(model_url)
model_path = os.path.join(models_dir, model_name)

def download(url, path):
    request = urllib.request.urlopen(url)
    total = int(request.headers.get('Content-Length', 0))
    with tqdm(total=total, desc='Downloading', unit='B', unit_scale=True, unit_divisor=1024) as progress:
        urllib.request.urlretrieve(url, path, reporthook=lambda count, block_size, total_size: progress.update(block_size))

if not os.path.exists(models_dir):
    os.makedirs(models_dir)

if not os.path.exists(model_path):
    download(model_url, model_path)

print("Checking roop requirements")
with open(req_file) as file:
    for package in file:
        try:
            python = sys.executable
            package = package.strip()

            if not launch.is_installed(package):
                print(f"Install {package}")
                launch.run_pip(
                    f"install {package}", f"sd-webui-roop requirement: {package}"
                )
            elif "==" in package:
                package_name, package_version = package.split("==")
                installed_version = pkg_resources.get_distribution(package_name).version
                if installed_version != package_version:
                    print(
                        f"Install {package}, {installed_version} vs {package_version}"
                    )
                    launch.run_pip(
                        f"install {package}",
                        f"sd-webui-roop requirement: changing {package_name} version from {installed_version} to {package_version}",
                    )

        except Exception as e:
            print(e)
            print(f"Warning: Failed to install {package}, roop will not work.")
            raise e


def ensure_onnxruntime():
    """Install an ONNX Runtime build that matches the machine.

    The extension used to pin ``onnxruntime==1.15.0`` in requirements.txt.  That
    is the **CPU-only** wheel: on a machine with a working GPU it either wins
    over ``onnxruntime-gpu`` or simply has no ``CUDAExecutionProvider``, so
    every face model ran on the CPU while the UI looked perfectly healthy.
    Pick the build from the hardware instead, and say so out loud.
    """
    has_gpu_build = launch.is_installed("onnxruntime-gpu")
    has_cpu_build = launch.is_installed("onnxruntime")

    if has_gpu_build and has_cpu_build:
        print(
            "Warning: both onnxruntime and onnxruntime-gpu are installed; the "
            "CPU package can shadow the GPU execution providers."
        )
        return
    if has_gpu_build:
        return

    cuda_available = False
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        cuda_available = False

    if has_cpu_build:
        if cuda_available:
            print(
                "roop: CUDA is available but only the CPU-only onnxruntime "
                "package is installed, so face models would run on the CPU. "
                "Run `pip uninstall -y onnxruntime` and "
                "`pip install onnxruntime-gpu` to use the GPU."
            )
        return

    package = "onnxruntime-gpu" if cuda_available else "onnxruntime"
    print(f"Install {package} (CUDA available: {cuda_available})")
    launch.run_pip(
        f"install {package}", f"sd-webui-roop requirement: {package}"
    )


ensure_onnxruntime()
