"""
Build the Cython+OpenMP stencil extension.

Usage:
    python setup_omp.py build_ext --inplace

Requirements: gcc with OpenMP support (default on Linux HPC clusters).
On macOS with Apple clang:  install libomp and set CC/LDFLAGS.
"""

from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np
import os

# Detect OpenMP support (Linux: -fopenmp, macOS with brew libomp: -Xpreprocessor -fopenmp)
import platform
if platform.system() == "Darwin":
    omp_compile = ["-Xpreprocessor", "-fopenmp"]
    omp_link    = ["-lomp"]
else:
    omp_compile = ["-fopenmp"]
    omp_link    = ["-fopenmp"]

ext = Extension(
    name="stencil_omp",
    sources=["stencil_omp.pyx"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-march=native"] + omp_compile,
    extra_link_args=omp_link,
    define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
)

setup(
    name="stencil_omp",
    ext_modules=cythonize(
        [ext],
        compiler_directives={
            "language_level": "3",
            "boundscheck":    False,
            "wraparound":     False,
            "cdivision":      True,
        },
        annotate=True,   # produces stencil_omp.html to inspect yellow lines
    ),
    include_dirs=[np.get_include()],
)
