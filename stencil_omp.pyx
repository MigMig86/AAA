"""
stencil_omp.pyx — Cython+OpenMP hot kernel for the FTCS stencil
================================================================
Provides a thread-parallel version of the inner FTCS loop using
OpenMP via Cython's `prange`.

Build:
    python setup_omp.py build_ext --inplace

Then import in heat2d_parallel.py:
    try:
        from stencil_omp import ftcs_omp
        USE_OMP = True
    except ImportError:
        USE_OMP = False

The function signature mirrors the pure-NumPy ftcs_update().
"""

# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

import numpy as np
cimport numpy as cnp
from cython.parallel import prange

ctypedef cnp.float64_t DTYPE_t


def ftcs_omp(cnp.ndarray[DTYPE_t, ndim=2] u,
             cnp.ndarray[DTYPE_t, ndim=2] u_new,
             double rx, double ry,
             int num_threads=0):
    """
    Thread-parallel FTCS update using OpenMP prange.

    Parameters
    ----------
    u, u_new    : 2-D float64 arrays (including halo rows/cols)
    rx, ry      : diffusion numbers  α*dt/dx², α*dt/dy²
    num_threads : OMP_NUM_THREADS override (0 = use all available)
    """
    cdef int ny = u.shape[0]
    cdef int nx = u.shape[1]
    cdef int j, i
    cdef double u_ij

    # prange creates an OpenMP parallel for loop
    for j in prange(1, ny - 1, nogil=True, num_threads=num_threads,
                    schedule="static"):
        for i in range(1, nx - 1):
            u_ij = u[j, i]
            u_new[j, i] = (u_ij
                + rx * (u[j, i+1] - 2.0*u_ij + u[j, i-1])
                + ry * (u[j+1, i] - 2.0*u_ij + u[j-1, i]))
