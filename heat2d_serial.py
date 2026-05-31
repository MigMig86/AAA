"""
Serial 2D Heat Equation Solver — Reference Implementation
==========================================================
Solves:  ∂u/∂t = α(∂²u/∂x² + ∂²u/∂y²)   on [0,1]×[0,1]

Used as:
  1. Correctness baseline: compare against parallel solution
  2. Serial timing for strong-scaling efficiency computation
  3. Sanity check for IC and BC implementation

Usage:
  python heat2d_serial.py --nx 500 --ny 500 --steps 200
  python heat2d_serial.py --nx 200 --ny 200 --steps 100 --compare parallel_result.npy
"""

import time
import argparse
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Serial 2D Heat Equation Solver")
    p.add_argument("--nx",     type=int,   default=500,        help="Grid width")
    p.add_argument("--ny",     type=int,   default=500,        help="Grid height")
    p.add_argument("--steps",  type=int,   default=200,        help="Time steps")
    p.add_argument("--alpha",  type=float, default=0.25,       help="Thermal diffusivity")
    p.add_argument("--bc",     type=str,   default="dirichlet",
                   choices=["dirichlet", "periodic"])
    p.add_argument("--save",   action="store_true")
    p.add_argument("--compare",type=str,   default=None,       help=".npy file to compare against")
    return p.parse_args()


def initial_condition(nx, ny):
    """Gaussian hot spot centred on the domain."""
    u  = np.zeros((ny, nx), dtype=np.float64)
    cx, cy = nx / 2.0, ny / 2.0
    sigma  = min(nx, ny) / 8.0
    gx = np.arange(nx)
    gy = np.arange(ny)
    GX, GY = np.meshgrid(gx, gy)
    u = np.exp(-((GX - cx)**2 + (GY - cy)**2) / (2.0 * sigma**2))
    return u


def apply_dirichlet(u):
    """Hot bottom wall (1.0), cold everywhere else."""
    u[0,  :] = 1.0    # South  (hot)
    u[-1, :] = 0.0    # North
    u[:,  0] = 0.0    # West
    u[:, -1] = 0.0    # East


def apply_periodic(u):
    """Wrap-around boundaries."""
    u[0,  :] = u[-2, :]
    u[-1, :] = u[1,  :]
    u[:,  0] = u[:, -2]
    u[:, -1] = u[:,  1]


def compute_dt(alpha, dx, dy, safety=0.4):
    return safety * (dx**2 * dy**2) / (2.0 * alpha * (dx**2 + dy**2))


def solve(args):
    nx, ny = args.nx, args.ny
    dx = 1.0 / (nx - 1)
    dy = 1.0 / (ny - 1)
    dt = compute_dt(args.alpha, dx, dy)
    rx = args.alpha * dt / dx**2
    ry = args.alpha * dt / dy**2

    print(f"  Grid {nx}×{ny}, steps={args.steps}, α={args.alpha}")
    print(f"  dx={dx:.4e}  dy={dy:.4e}  dt={dt:.4e}")
    print(f"  rx={rx:.4f}  ry={ry:.4f}  "
          f"Stability={'✓ STABLE' if rx+ry<=0.5 else '✗ UNSTABLE'}")

    u     = initial_condition(nx, ny)
    u_new = np.empty_like(u)

    if args.bc == "dirichlet":
        apply_dirichlet(u)

    t_start = time.perf_counter()

    for step in range(args.steps):
        # Apply boundary conditions
        if args.bc == "periodic":
            apply_periodic(u)
        else:
            apply_dirichlet(u)

        # FTCS stencil (vectorised NumPy)
        u_new[1:-1, 1:-1] = (
            u[1:-1, 1:-1]
            + rx * (u[1:-1, 2:]   - 2.0*u[1:-1, 1:-1] + u[1:-1, :-2])
            + ry * (u[2:,   1:-1] - 2.0*u[1:-1, 1:-1] + u[:-2,  1:-1])
        )

        # Re-enforce BCs on updated field
        if args.bc == "dirichlet":
            apply_dirichlet(u_new)
        else:
            apply_periodic(u_new)

        u, u_new = u_new, u

    elapsed = time.perf_counter() - t_start
    total_cells   = nx * ny * args.steps
    mcells_per_sec = 1e-6 * total_cells / elapsed

    print(f"\n  Wall time : {elapsed:.3f} s")
    print(f"  Throughput: {mcells_per_sec:.2f} M cell-steps/s")
    print(f"  Max |u|   : {np.max(np.abs(u)):.6f}")
    print(f"  L2 norm   : {np.linalg.norm(u):.6f}")

    return u, elapsed


def compare_solutions(u_serial, fname, nx, ny):
    """
    Load a parallel solution and compute the relative L2 error.
    Both grids must have the same dimensions.
    """
    try:
        u_parallel = np.load(fname)
    except FileNotFoundError:
        print(f"  [Compare] File not found: {fname}")
        return

    if u_serial.shape != u_parallel.shape:
        print(f"  [Compare] Shape mismatch: serial {u_serial.shape} vs parallel {u_parallel.shape}")
        return

    diff   = u_serial - u_parallel
    rel_l2 = np.linalg.norm(diff) / (np.linalg.norm(u_serial) + 1e-15)
    max_ae = np.max(np.abs(diff))

    print(f"\n  [Comparison vs {fname}]")
    print(f"  Relative L2 error : {rel_l2:.3e}")
    print(f"  Max absolute error: {max_ae:.3e}")
    if rel_l2 < 1e-10:
        print("  Result: IDENTICAL ✓")
    elif rel_l2 < 1e-6:
        print("  Result: MATCH (within floating-point tolerance) ✓")
    else:
        print("  Result: MISMATCH ✗ — check BCs and decomposition")


def main():
    args = parse_args()
    print("\n" + "="*50)
    print("  Serial 2D Heat Equation Solver")
    print("="*50)

    u, elapsed = solve(args)

    if args.save:
        fname = f"heat2d_serial_{args.nx}x{args.ny}.npy"
        np.save(fname, u)
        print(f"  Saved → {fname}")

    if args.compare:
        compare_solutions(u, args.compare, args.nx, args.ny)

    print()


if __name__ == "__main__":
    main()
