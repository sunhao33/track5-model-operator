"""
Build script for laplacian torch C++ extension (PINN 5-point stencil).

Usage:
    python setup.py install          # install into current environment
    python setup.py develop          # develop mode

Or compile on-the-fly:
    import torch.utils.cpp_extension
    lap = torch.utils.cpp_extension.load(
        name='laplacian',
        sources=['laplacian.cpp'],
        verbose=True,
    )
"""

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name='laplacian',
    version='1.0.0',
    author='sunhao33',
    description='C++ torch.extension for PINN Laplacian 5-point stencil kernel',
    ext_modules=[
        CppExtension(
            name='laplacian',
            sources=['laplacian.cpp'],
            extra_compile_args=['-O3'],
        ),
    ],
    cmdclass={'build_ext': BuildExtension},
    python_requires='>=3.9',
)
