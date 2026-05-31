# Scalable 2D Heat Equation Solver
### Parallel Finite-Difference with mpi4py — Domain Decomposition

---

## Table of Contents
1. [Mathematical Background](#1-mathematical-background)
2. [Architecture Overview](#2-architecture-overview)
3. [File Structure](#3-file-structure)
4. [Installation](#4-installation)
5. [Quick Start](#5-quick-start)
6. [Key Concepts Deep Dive](#6-key-concepts-deep-dive)
7. [Scaling Studies](#7-scaling-studies)
8. [Bonus: OpenMP Hybrid Parallelism](#8-bonus-openmp-hybrid-parallelism)
9. [Validation Guide](#9-validation-guide)
10. [Profiling & Tuning](#10-profiling--tuning)

---

## 1. Mathematical Background

We solve the 2D heat (diffusion) equation:

```
∂u/∂t = α ( ∂²u/∂x² + ∂²u/∂y² )
```

on the domain `[0,1] × [0,1]` using the **FTCS** (Forward-Time, Centered-Space)
explicit finite-difference scheme:

```
u[j,i]^{n+1} = u[j,i]^n
    + rx * (u[j,i+1]^n - 2u[j,i]^n + u[j,i-1]^n)   ← x-diffusion
    + ry * (u[j+1,i]^n - 2u[j,i]^n + u[j-1,i]^n)   ← y-diffusion
```

where `rx = α·dt/dx²` and `ry = α·dt/dy²`.

### Von Neumann Stability Criterion
```
rx + ry ≤ 0.5   →   dt ≤ 0.4 · dx²·dy² / (2α(dx²+dy²))
```
The solver auto-computes a stable `dt` from the grid spacing.

---

## 2. Architecture Overview

### 2-D Cartesian Domain Decomposition

```
  Global 10×8 grid decomposed across a 2×4 process grid (8 ranks):

  ┌─────────┬─────────┬─────────┬─────────┐  ← Global grid
  │  P(0,0) │  P(0,1) │  P(0,2) │  P(0,3) │
  │  rank 0 │  rank 1 │  rank 2 │  rank 3 │
  ├─────────┼─────────┼─────────┼─────────┤
  │  P(1,0) │  P(1,1) │  P(1,2) │  P(1,3) │
  │  rank 4 │  rank 5 │  rank 6 │  rank 7 │
  └─────────┴─────────┴─────────┴─────────┘
```

### Halo (Ghost Cell) Layout (rank 1 detail)

```
  ┌─────────────────────────────────────────┐
  │ HALO ROW (from north neighbour P(1,1))  │  row 0
  ├──────┬──────────────────────────┬───────┤
  │HALO  │                          │ HALO  │
  │COL   │   INTERIOR CELLS         │  COL  │
  │(from │   owned by rank 1        │(from  │  rows 1..local_ny
  │west) │   (local_ny × local_nx)  │ east) │
  ├──────┴──────────────────────────┴───────┤
  │ HALO ROW (from south neighbour P(-1,1)) │  row local_ny+1
  └─────────────────────────────────────────┘
```

### Halo Exchange Communication Pattern

```
  Each time step, 4 point-to-point messages per rank:

       N neighbour
          ↑ ↓
  W ← → rank → ← E
          ↑ ↓
       S neighbour

  Non-blocking version allows overlapping:
  ┌──────────────────────────────────────────────┐
  │  Isend/Irecv (halos)  ← starts early         │
  │         │                                     │
  │  Compute interior (deep cells)  ← overlap!   │
  │         │                                     │
  │  Waitall + border cells                       │
  └──────────────────────────────────────────────┘
```

---

## 3. File Structure

```
heat2d_mpi/
├── heat2d_parallel.py      ← Main MPI solver (all key concepts here)
├── heat2d_serial.py        ← Reference serial implementation
├── scaling_analysis.py     ← Strong/weak scaling metrics & plots
├── stencil_omp.pyx         ← Bonus: Cython+OpenMP stencil kernel
├── setup_omp.py            ← Build script for the Cython extension
├── slurm_strong_scaling.sh ← SLURM job: sweep ranks, fixed grid
├── slurm_weak_scaling.sh   ← SLURM job: sweep ranks, scaled grid
└── README.md               ← This file
```

---

## 4. Installation

```bash
# Core dependencies
pip install mpi4py numpy

# Optional: plotting for scaling analysis
pip install matplotlib

# Optional: Cython+OpenMP kernel (see §8)
pip install cython
python setup_omp.py build_ext --inplace
```

Verify MPI is working:
```bash
mpirun -n 4 python -c "from mpi4py import MPI; print(MPI.COMM_WORLD.Get_rank())"
```

---

## 5. Quick Start

### Correctness check (small grid, 1–4 ranks)
```bash
mpirun -n 4 python heat2d_parallel.py --nx 40 --ny 40 --steps 50 --validate --profile
```

### Medium run — 16 ranks
```bash
mpirun -n 16 python heat2d_parallel.py \
    --nx 2000 --ny 2000 --steps 500 \
    --bc dirichlet --profile --save
```

### Large run with communication overlap — 64 ranks
```bash
mpirun -n 64 python heat2d_parallel.py \
    --nx 8000 --ny 8000 --steps 200 \
    --bc dirichlet --overlap --profile
```

### Weak scaling mode
```bash
# Each rank owns ~500×500 cells; grid grows automatically
mpirun -n 16 python heat2d_parallel.py \
    --nx 500 --ny 500 --steps 100 --weak-scale --profile
```

### Serial reference for comparison
```bash
python heat2d_serial.py --nx 1000 --ny 1000 --steps 200 --save
mpirun -n 4 python heat2d_parallel.py \
    --nx 1000 --ny 1000 --steps 200 --save --bc dirichlet
python heat2d_serial.py --compare heat2d_1000x1000_n4.npy
```

### Scaling analysis
```bash
python scaling_analysis.py --demo --mode both --plot
# Or with real data:
python scaling_analysis.py --mode strong --data results_strong.csv --plot
```

---

## 6. Key Concepts Deep Dive

### 6.1 Domain Decomposition (`CartGrid` class)

`MPI.Compute_dims(size, [0,0])` factorises the rank count into a
near-square 2-D layout (e.g. 16 → 4×4, 12 → 3×4).

Each rank computes its local sub-grid with a *block distribution*:
```python
base  = n_global // nprocs
extra = n_global  % nprocs
start = coord * base + min(coord, extra)
size  = base + (1 if coord < extra else 0)
```
This distributes remainder cells one-per-rank from the front, so no
rank is more than 1 cell larger than any other — important for load balance.

### 6.2 Ghost / Halo Cells

Each rank allocates `(local_ny + 2) × (local_nx + 2)` cells.
The extra ring of cells holds **copies of neighbour interior data** from
the previous step.  Without halos, the stencil at boundary cells would
require off-rank data in the middle of the computation.

### 6.3 Non-Blocking Communication & Overlap

```python
reqs = halo_exchange_nonblocking_start(u, grid, bufs)  # Isend/Irecv
ftcs_update_interior_only(u, u_new, rx, ry)            # compute while comms fly
halo_exchange_nonblocking_finish(u, grid, bufs, reqs)  # Waitall
ftcs_update_border_cells(u, u_new, rx, ry)             # border needs fresh halos
```

This hides latency when the interior region is large enough to keep
the CPU busy during the halo transfer (~10–40% speedup on >32 ranks).

### 6.4 Boundary Conditions

| Mode       | Behaviour                                               |
|------------|---------------------------------------------------------|
| Dirichlet  | Fixed values on physical edges; hot bottom (u=1), rest 0 |
| Periodic   | `MPI_PROC_NULL` becomes a valid wrap-around rank        |

In periodic mode the `CartGrid` constructor sets `periods=[True, True]`
and MPI wraps neighbour ranks automatically — no special-casing needed
in the halo exchange code.

---

## 7. Scaling Studies

### 7.1 Strong Scaling
Run the solver on the *same* grid with increasing rank counts.
Ideal speedup = N; real speedup limited by Amdahl's law and comm overhead.

```bash
sbatch slurm_strong_scaling.sh
```

**Expected result** (10000×10000, 200 steps):

| Ranks | Speedup | Efficiency |
|-------|---------|------------|
|     1 |   1.0×  |    100%    |
|     4 |   3.8×  |     95%    |
|    16 |  14.1×  |     88%    |
|    64 |  48.3×  |     75%    |
|   256 | 152.0×  |     59%    |

### 7.2 Weak Scaling
Each rank owns a constant tile (~500×500). The global grid grows as
`sqrt(N) × sqrt(N)`. Ideal = 100% flat efficiency.

```bash
sbatch slurm_weak_scaling.sh
```

**Expected result** (500×500 per rank):

| Ranks | Grid         | Efficiency |
|-------|--------------|------------|
|     1 |   500×500    |    100%    |
|     4 |  1000×1000   |     96%    |
|    16 |  2000×2000   |     91%    |
|    64 |  4000×4000   |     85%    |
|   256 |  8000×8000   |     78%    |

### 7.3 Analysing Results

```bash
# Parse SLURM logs and plot
python scaling_analysis.py --mode strong --data results_strong_<jobid>.csv --plot
python scaling_analysis.py --mode weak   --data results_weak_<jobid>.csv   --plot
# Open strong_scaling.png  and  weak_scaling.png
```

---

## 8. Bonus: OpenMP Hybrid Parallelism

For multi-core nodes, combine **MPI between nodes** with **OpenMP threads within a node**:

```bash
# Build the Cython extension
python setup_omp.py build_ext --inplace

# Launch: 1 MPI rank per node, 32 OpenMP threads per rank
OMP_NUM_THREADS=32 mpirun -n 8 --map-by node python heat2d_parallel.py \
    --nx 10000 --ny 10000 --steps 200
```

To use it, add to `heat2d_parallel.py`:
```python
try:
    from stencil_omp import ftcs_omp
    USE_OMP = True
except ImportError:
    USE_OMP = False

# In run_solver, replace ftcs_update(...) with:
if USE_OMP:
    ftcs_omp(u, u_new, rx, ry, num_threads=int(os.environ.get("OMP_NUM_THREADS",1)))
else:
    ftcs_update(u, u_new, rx, ry)
```

The Cython prange loop achieves near-linear intra-node threading speedup
because the stencil is embarrassingly parallel across rows.

---

## 9. Validation Guide

### 9.1 Halo Correctness

```bash
# Run with --validate on 1/2/4 ranks and check for PASSED
mpirun -n 1 python heat2d_parallel.py --nx 8 --ny 8 --steps 1 --validate
mpirun -n 4 python heat2d_parallel.py --nx 8 --ny 8 --steps 1 --validate
```

### 9.2 Serial vs Parallel Comparison

```bash
python heat2d_serial.py --nx 200 --ny 200 --steps 100 --save
mpirun -n 4 python heat2d_parallel.py --nx 200 --ny 200 --steps 100 --save
python heat2d_serial.py --nx 200 --ny 200 --steps 100 \
    --compare heat2d_200x200_n4.npy
# Expected: Relative L2 error < 1e-14
```

### 9.3 Conservation Check

The total "heat" `∑u·dx·dy` should be approximately conserved for periodic BCs
(barring BC-induced changes). Check with:
```python
import numpy as np
u = np.load("heat2d_Nx_Ny_nP.npy")
print(f"Total heat: {u.sum() * (1/(Nx-1)) * (1/(Ny-1)):.6f}")
```

---

## 10. Profiling & Tuning

### Built-in Timer Breakdown

```bash
mpirun -n 16 python heat2d_parallel.py --nx 4000 --ny 4000 --steps 200 --profile
```

Output includes per-metric max/mean across all ranks and communication fraction.

### Tips for Reducing Communication Overhead

| Symptom                    | Fix                                              |
|----------------------------|--------------------------------------------------|
| Comm% > 30% at 64 ranks    | Increase local tile size (larger grid or fewer ranks) |
| Large comm/comp imbalance  | Enable `--overlap` flag                          |
| Rank imbalance             | Check `MPI.Compute_dims` gives square layout     |
| Load imbalance at boundary | Grid should be divisible by rank count           |

### External Tools

```bash
# mpiP lightweight MPI profiler
module load mpiP
mpirun -n 64 python heat2d_parallel.py ...
# generates mpiP report automatically

# Darshan I/O tracing (if --save is used)
module load darshan-runtime
# logs appear in $DARSHAN_LOG_DIR
```
