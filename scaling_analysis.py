"""
Scaling Analysis for the 2D Heat Equation Solver
=================================================
Parses timing output from heat2d_parallel.py runs and computes:
  - Strong scaling: efficiency = T(1) / (N * T(N))
  - Weak scaling:   efficiency = T(1) / T(N)
  - Communication fraction vs. rank count
  - Roofline-style throughput table

Usage:
  python scaling_analysis.py --mode strong --data timings_strong.csv
  python scaling_analysis.py --mode weak   --data timings_weak.csv
  python scaling_analysis.py --demo         # generates synthetic demo data

CSV format (no header):
  nranks, nx, ny, steps, total_time, comm_time, comp_time
  e.g.:    1,1000,1000,200,42.3,0.0,41.8
           4,1000,1000,200,11.2,0.8,10.0
          16,1000,1000,200, 3.4,0.6, 2.7
"""

import argparse
import sys
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")   # non-interactive backend for HPC
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ──────────────────────────────────────────────────────────────────────────────
# Synthetic demo data (Amdahl's law with communication overhead model)
# ──────────────────────────────────────────────────────────────────────────────

AMDAHL_SERIAL_FRACTION = 0.005     # 0.5% serial overhead
COMM_OVERHEAD_PER_RANK = 0.002     # 0.2% communication penalty per rank

def synthetic_strong_scaling(n_serial=42.3, ranks=(1,2,4,8,16,32,64,128,256)):
    rows = []
    for n in ranks:
        t_ideal  = n_serial / n
        t_serial = AMDAHL_SERIAL_FRACTION * n_serial
        t_comm   = COMM_OVERHEAD_PER_RANK * n * n_serial / n  # grows slowly
        t_total  = t_serial + t_ideal + t_comm
        t_comp   = t_total - t_comm
        rows.append((n, 1000, 1000, 200, t_total, t_comm, t_comp))
    return rows


def synthetic_weak_scaling(t_base=5.2, ranks=(1,2,4,8,16,32,64,128,256)):
    rows = []
    for n in ranks:
        scale    = int(np.sqrt(n))
        nx = ny  = 1000 * scale
        t_comm   = COMM_OVERHEAD_PER_RANK * n * t_base    # grows with n
        t_total  = t_base + t_comm
        t_comp   = t_base
        rows.append((n, nx, ny, 200, t_total, t_comm, t_comp))
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# Parsing
# ──────────────────────────────────────────────────────────────────────────────

def load_csv(path):
    data = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) < 7:
                continue
            nranks, nx, ny, steps = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
            total, comm, comp     = float(parts[4]), float(parts[5]), float(parts[6])
            data.append((nranks, nx, ny, steps, total, comm, comp))
    return sorted(data, key=lambda r: r[0])


# ──────────────────────────────────────────────────────────────────────────────
# Metrics computation
# ──────────────────────────────────────────────────────────────────────────────

def compute_strong_metrics(data):
    """
    data: list of (nranks, nx, ny, steps, total, comm, comp)
    Returns list of dicts with scaling metrics.
    """
    t1 = None
    results = []
    for row in data:
        n, nx, ny, steps, total, comm, comp = row
        if t1 is None:
            t1 = total
        speedup    = t1 / total
        efficiency = speedup / n * 100.0    # percent
        comm_frac  = 100.0 * comm / total
        mcells     = 1e-6 * nx * ny * steps / total
        results.append({
            "nranks":     n,
            "total":      total,
            "comm":       comm,
            "comp":       comp,
            "speedup":    speedup,
            "efficiency": efficiency,
            "comm_frac":  comm_frac,
            "mcells":     mcells,
        })
    return results


def compute_weak_metrics(data):
    """Weak scaling: efficiency = T(1) / T(N)  (constant work per rank)."""
    t1 = None
    results = []
    for row in data:
        n, nx, ny, steps, total, comm, comp = row
        if t1 is None:
            t1 = total
        efficiency = t1 / total * 100.0
        comm_frac  = 100.0 * comm / total
        mcells     = 1e-6 * nx * ny * steps / total
        results.append({
            "nranks":     n,
            "nx": nx, "ny": ny,
            "total":      total,
            "comm":       comm,
            "comp":       comp,
            "efficiency": efficiency,
            "comm_frac":  comm_frac,
            "mcells":     mcells,
        })
    return results


# ──────────────────────────────────────────────────────────────────────────────
# Console reporting
# ──────────────────────────────────────────────────────────────────────────────

def print_strong_table(results):
    hdr = f"  {'Ranks':>6}  {'Time(s)':>9}  {'Speedup':>8}  {'Effic%':>7}  " \
          f"{'Comm(s)':>8}  {'Comm%':>6}  {'MCells/s':>10}"
    print("\n  ── STRONG SCALING ──────────────────────────────────────────────")
    print(hdr)
    print("  " + "─"*72)
    for r in results:
        ideal = results[0]["total"] / r["nranks"]
        print(f"  {r['nranks']:>6}  {r['total']:>9.3f}  {r['speedup']:>8.2f}x  "
              f"{r['efficiency']:>6.1f}%  {r['comm']:>8.3f}  {r['comm_frac']:>5.1f}%  "
              f"{r['mcells']:>10.1f}")
    print()


def print_weak_table(results):
    hdr = f"  {'Ranks':>6}  {'Grid':>12}  {'Time(s)':>9}  {'Effic%':>7}  " \
          f"{'Comm%':>6}  {'MCells/s':>10}"
    print("\n  ── WEAK SCALING ────────────────────────────────────────────────")
    print(hdr)
    print("  " + "─"*60)
    for r in results:
        grid = f"{r['nx']}×{r['ny']}"
        print(f"  {r['nranks']:>6}  {grid:>12}  {r['total']:>9.3f}  "
              f"{r['efficiency']:>6.1f}%  {r['comm_frac']:>5.1f}%  "
              f"{r['mcells']:>10.1f}")
    print()


# ──────────────────────────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────────────────────────

def plot_strong_scaling(results, outfile="strong_scaling.png"):
    if not HAS_MPL:
        print("  matplotlib not available — skipping plot")
        return

    ranks   = [r["nranks"]     for r in results]
    eff     = [r["efficiency"] for r in results]
    speedup = [r["speedup"]    for r in results]
    cf      = [r["comm_frac"]  for r in results]

    fig = plt.figure(figsize=(14, 5))
    fig.suptitle("Strong Scaling — 2D Heat Equation (MPI)", fontsize=13, fontweight="bold")
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    # ── Panel 1: Speedup ────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(ranks, speedup, "o-", color="#2196F3", lw=2, label="Measured")
    ax1.plot(ranks, ranks,   "--", color="#9E9E9E", lw=1, label="Ideal")
    ax1.set_xscale("log", base=2); ax1.set_yscale("log", base=2)
    ax1.set_xlabel("MPI Ranks"); ax1.set_ylabel("Speedup")
    ax1.set_title("Speedup"); ax1.legend(); ax1.grid(True, alpha=0.3)
    ax1.set_xticks(ranks)
    ax1.set_xticklabels([str(r) for r in ranks], rotation=45, ha="right")

    # ── Panel 2: Parallel efficiency ─────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(ranks, eff, "s-", color="#4CAF50", lw=2)
    ax2.axhline(100, color="#9E9E9E", ls="--", lw=1)
    ax2.fill_between(ranks, eff, 100, alpha=0.15, color="#F44336", label="Overhead")
    ax2.set_xscale("log", base=2)
    ax2.set_xlabel("MPI Ranks"); ax2.set_ylabel("Parallel Efficiency (%)")
    ax2.set_title("Efficiency"); ax2.set_ylim(0, 110); ax2.grid(True, alpha=0.3)
    ax2.set_xticks(ranks)
    ax2.set_xticklabels([str(r) for r in ranks], rotation=45, ha="right")

    # ── Panel 3: Communication fraction ──────────────────────────────────
    ax3 = fig.add_subplot(gs[2])
    ax3.plot(ranks, cf, "^-", color="#FF5722", lw=2)
    ax3.set_xscale("log", base=2)
    ax3.set_xlabel("MPI Ranks"); ax3.set_ylabel("Communication (%)")
    ax3.set_title("Communication Fraction"); ax3.grid(True, alpha=0.3)
    ax3.set_xticks(ranks)
    ax3.set_xticklabels([str(r) for r in ranks], rotation=45, ha="right")

    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    print(f"  Saved → {outfile}")
    plt.close(fig)


def plot_weak_scaling(results, outfile="weak_scaling.png"):
    if not HAS_MPL:
        print("  matplotlib not available — skipping plot")
        return

    ranks = [r["nranks"]     for r in results]
    eff   = [r["efficiency"] for r in results]
    cf    = [r["comm_frac"]  for r in results]
    mcs   = [r["mcells"]     for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("Weak Scaling — 2D Heat Equation (MPI)", fontsize=13, fontweight="bold")

    # Efficiency
    axes[0].plot(ranks, eff, "o-", color="#9C27B0", lw=2)
    axes[0].axhline(100, color="#9E9E9E", ls="--", lw=1)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("MPI Ranks"); axes[0].set_ylabel("Weak Scaling Efficiency (%)")
    axes[0].set_title("Efficiency"); axes[0].set_ylim(0, 110); axes[0].grid(True, alpha=0.3)
    axes[0].set_xticks(ranks)
    axes[0].set_xticklabels([str(r) for r in ranks], rotation=45, ha="right")

    # Comm fraction
    axes[1].plot(ranks, cf, "^-", color="#FF9800", lw=2)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("MPI Ranks"); axes[1].set_ylabel("Communication (%)")
    axes[1].set_title("Communication Fraction"); axes[1].grid(True, alpha=0.3)
    axes[1].set_xticks(ranks)
    axes[1].set_xticklabels([str(r) for r in ranks], rotation=45, ha="right")

    # Throughput
    axes[2].plot(ranks, mcs, "s-", color="#009688", lw=2)
    axes[2].set_xscale("log", base=2)
    axes[2].set_xlabel("MPI Ranks"); axes[2].set_ylabel("M cell-steps / s")
    axes[2].set_title("Throughput"); axes[2].grid(True, alpha=0.3)
    axes[2].set_xticks(ranks)
    axes[2].set_xticklabels([str(r) for r in ranks], rotation=45, ha="right")

    plt.tight_layout()
    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    print(f"  Saved → {outfile}")
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# Amdahl's Law fit
# ──────────────────────────────────────────────────────────────────────────────

def fit_amdahl(results_strong):
    """
    Fit Amdahl's law:  S(n) = 1 / (f + (1-f)/n)
    Returns the serial fraction `f` via least-squares.
    """
    ranks   = np.array([r["nranks"]  for r in results_strong], dtype=float)
    speedup = np.array([r["speedup"] for r in results_strong], dtype=float)

    # Grid search over f in [0, 0.5]
    f_vals = np.linspace(0.0001, 0.5, 5000)
    residuals = []
    for f in f_vals:
        s_model = 1.0 / (f + (1.0 - f) / ranks)
        residuals.append(np.sum((s_model - speedup)**2))
    best_f = f_vals[np.argmin(residuals)]
    max_speedup_theory = 1.0 / best_f

    print(f"  Amdahl fit:  serial fraction f = {best_f*100:.2f}%")
    print(f"               theoretical max speedup = {max_speedup_theory:.1f}×")
    return best_f


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode",  default="strong", choices=["strong", "weak", "both"])
    p.add_argument("--data",  default=None,     help="CSV file with timing data")
    p.add_argument("--demo",  action="store_true", help="Use synthetic demo data")
    p.add_argument("--plot",  action="store_true", help="Generate PNG plots")
    args = p.parse_args()

    print("\n" + "═"*60)
    print("  Scaling Analysis — 2D Heat Equation MPI Solver")
    print("═"*60)

    if args.demo or args.data is None:
        print("  Using synthetic demo data (Amdahl model)\n")
        strong_data = synthetic_strong_scaling()
        weak_data   = synthetic_weak_scaling()
    else:
        data = load_csv(args.data)
        strong_data = data
        weak_data   = data

    if args.mode in ("strong", "both"):
        sr = compute_strong_metrics(strong_data)
        print_strong_table(sr)
        fit_amdahl(sr)
        if args.plot:
            plot_strong_scaling(sr)

    if args.mode in ("weak", "both"):
        wr = compute_weak_metrics(weak_data)
        print_weak_table(wr)
        if args.plot:
            plot_weak_scaling(wr)

    print()


if __name__ == "__main__":
    main()
