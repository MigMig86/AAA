#!/usr/bin/env bash
# =============================================================================
# SLURM Job Script — Weak Scaling Study
# 2D Heat Equation Solver with mpi4py
#
# Weak scaling: each rank keeps ~NX_PER_RANK × NY_PER_RANK cells.
# The global grid grows proportionally as sqrt(N) × sqrt(N).
#
# Submit:  sbatch slurm_weak_scaling.sh
# =============================================================================
#SBATCH --job-name=heat2d_weak
#SBATCH --output=logs/weak_%j_%t.out
#SBATCH --error=logs/weak_%j_%t.err
#SBATCH --time=02:00:00
#SBATCH --partition=compute
#SBATCH --account=myproject
#SBATCH --exclusive
#SBATCH --constraint=ib

module purge
module load python/3.11
module load openmpi/4.1.5
module load numpy/1.26

# ── Configuration ─────────────────────────────────────────────────────────────
# BASE_NX × BASE_NY = problem size per rank (constant in weak scaling)
BASE_NX=500
BASE_NY=500
STEPS=200
BC=dirichlet
SCRIPT="$SLURM_SUBMIT_DIR/heat2d_parallel.py"
RESULTS="$SLURM_SUBMIT_DIR/results_weak_${SLURM_JOB_ID}.csv"
LOGDIR="$SLURM_SUBMIT_DIR/logs"
mkdir -p "$LOGDIR"

echo "# nranks,nx,ny,steps,total_time,comm_time,comp_time" > "$RESULTS"

CORES_PER_NODE=32

for NRANKS in 1 2 4 8 16 32 64 128 256; do
    # Scale grid: each rank keeps BASE_NX × BASE_NY interior cells
    SCALE=$(python3 -c "import math; print(int(math.ceil(math.sqrt($NRANKS))))")
    NX=$(( BASE_NX * SCALE ))
    NY=$(( BASE_NY * SCALE ))

    NNODES=$(( (NRANKS + CORES_PER_NODE - 1) / CORES_PER_NODE ))
    NNODES=$(( NNODES < 1 ? 1 : NNODES ))

    echo "────────────────────────────────────────────────────"
    echo "N=${NRANKS} ranks, grid=${NX}×${NY} (${NNODES} nodes)"

    OUTPUT=$(srun --ntasks=${NRANKS} \
                  --nodes=${NNODES} \
                  --ntasks-per-node=$(( NRANKS < CORES_PER_NODE ? NRANKS : CORES_PER_NODE )) \
                  --cpus-per-task=1 \
                  python "$SCRIPT" \
                    --nx $NX --ny $NY --steps $STEPS --bc $BC \
                    --profile 2>&1)

    echo "$OUTPUT"

    TOTAL=$(echo "$OUTPUT" | grep "^  total" | awk '{print $2}' | tr -d 's')
    COMM=$( echo "$OUTPUT" | grep "^  comm"  | awk '{print $2}' | tr -d 's')
    COMP=$( echo "$OUTPUT" | grep "^  comp"  | awk '{print $2}' | tr -d 's')

    if [[ -n "$TOTAL" ]]; then
        echo "${NRANKS},${NX},${NY},${STEPS},${TOTAL},${COMM},${COMP}" >> "$RESULTS"
    fi
done

echo ""
echo "Results written to: $RESULTS"
echo "Run: python scaling_analysis.py --mode weak --data $RESULTS --plot"
