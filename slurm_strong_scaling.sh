#!/usr/bin/env bash
# =============================================================================
# SLURM Job Script — Strong Scaling Study
# 2D Heat Equation Solver with mpi4py
#
# Submit:  sbatch slurm_strong_scaling.sh
# =============================================================================
#SBATCH --job-name=heat2d_strong
#SBATCH --output=logs/strong_%j_%t.out
#SBATCH --error=logs/strong_%j_%t.err
#SBATCH --time=02:00:00
#SBATCH --partition=compute           # adjust to your cluster's partition name
#SBATCH --account=myproject           # adjust to your allocation
#SBATCH --exclusive                   # avoid noisy-neighbour effects
#SBATCH --constraint=ib               # InfiniBand fabric (if available)

# ── Cluster-specific module loads ────────────────────────────────────────────
module purge
module load python/3.11
module load openmpi/4.1.5
module load numpy/1.26

# ── Configuration ─────────────────────────────────────────────────────────────
NX=10000          # Fixed global grid (strong scaling: grid stays constant)
NY=10000
STEPS=200
BC=dirichlet
SCRIPT="$SLURM_SUBMIT_DIR/heat2d_parallel.py"
RESULTS="$SLURM_SUBMIT_DIR/results_strong_${SLURM_JOB_ID}.csv"
LOGDIR="$SLURM_SUBMIT_DIR/logs"
mkdir -p "$LOGDIR"

echo "# nranks,nx,ny,steps,total_time,comm_time,comp_time" > "$RESULTS"

# ── Sweep over rank counts ────────────────────────────────────────────────────
for NRANKS in 1 2 4 8 16 32 64 128 256; do
    # Calculate nodes needed (assume 32 cores/node — adjust to your cluster)
    CORES_PER_NODE=32
    NNODES=$(( (NRANKS + CORES_PER_NODE - 1) / CORES_PER_NODE ))
    NNODES=$(( NNODES < 1 ? 1 : NNODES ))

    echo "────────────────────────────────────────────────────"
    echo "Running N=${NRANKS} ranks on ${NNODES} nodes"

    # srun launches within the SLURM allocation
    OUTPUT=$(srun --ntasks=${NRANKS} \
                  --nodes=${NNODES} \
                  --ntasks-per-node=$(( NRANKS < CORES_PER_NODE ? NRANKS : CORES_PER_NODE )) \
                  --cpus-per-task=1 \
                  python "$SCRIPT" \
                    --nx $NX --ny $NY --steps $STEPS --bc $BC \
                    --profile 2>&1)

    echo "$OUTPUT"

    # Extract timing from PERFORMANCE REPORT section
    TOTAL=$(echo "$OUTPUT" | grep "^  total" | awk '{print $2}' | tr -d 's')
    COMM=$( echo "$OUTPUT" | grep "^  comm"  | awk '{print $2}' | tr -d 's')
    COMP=$( echo "$OUTPUT" | grep "^  comp"  | awk '{print $2}' | tr -d 's')

    if [[ -n "$TOTAL" ]]; then
        echo "${NRANKS},${NX},${NY},${STEPS},${TOTAL},${COMM},${COMP}" >> "$RESULTS"
    else
        echo "  WARNING: could not parse timing for N=${NRANKS}"
    fi
done

echo ""
echo "Results written to: $RESULTS"
echo "Run: python scaling_analysis.py --mode strong --data $RESULTS --plot"
