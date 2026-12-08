import os
from pathlib import Path
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

root = Path(__file__).parent
csrc_dir = root / "csrc"

ext_modules = []
if os.environ.get("BUILD_CUDA_EXT", "1") == "1":
    ext_modules.append(
        CUDAExtension(
            name="dense3d_resolvable._local_simplex_cuda",
            sources=[
                str(csrc_dir / "bindings.cpp"),
                str(csrc_dir / "local_simplex_kernel.cu"),
            ],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "--use_fast_math",
                    "-gencode=arch=compute_80,code=sm_80",  # Sapelo A100
                    "-gencode=arch=compute_86,code=sm_86",  # Workstation Ampere
                    "-gencode=arch=compute_87,code=sm_87",  # Jetson Orin NX / AGX
                    "-gencode=arch=compute_90,code=sm_90",  # Sapelo H100
                ],
            },
        )
    )

setup(
    name="dense3d_resolvable",
    version="2.1.0",
    packages=find_packages(),
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},
)