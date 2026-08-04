"""
Build script for complex_matmul torch C++ extension.

Usage:
    python setup.py install          # install into current environment
    python setup.py build develop    # develop mode
    pip install -e .                 # editable install

Or compile on-the-fly without setup.py:
    import torch.utils.cpp_extension
    cm = torch.utils.cpp_extension.load(
        name='complex_matmul',
        sources=['complex_matmul.cpp'],
        verbose=True,
    )
"""

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name='complex_matmul',
    version='1.0.0',
    author='sunhao33',
    description='C++ torch.extension for FNO SpectralConv2d complex matrix multiplication',
    ext_modules=[
        CppExtension(
            name='complex_matmul',
            sources=['complex_matmul.cpp'],
            extra_compile_args=['-O3'],
        ),
    ],
    cmdclass={'build_ext': BuildExtension},
    python_requires='>=3.9',
)
