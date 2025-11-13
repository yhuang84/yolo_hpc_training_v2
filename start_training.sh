#!/bin/bash

# ============================================================================
# Simplified Training Submission Script
# Reads configuration from config.yaml and submits initial job
# All auto-resubmit logic is handled by train_model.py
# ============================================================================

set -e  # Exit on error

echo "=============================================="
echo "📋 Loading Configuration..."
echo "=============================================="

# Read config
NUM_CPUS=$(python3 -c "import yaml; c=yaml.safe_load(open('config.yaml')); print(c['num_cpus'] + c['num_gpus'])")
TIME_LIMIT=$(python3 -c "import yaml; print(yaml.safe_load(open('config.yaml'))['time_limit'])")
QUEUE=$(python3 -c "import yaml; print(yaml.safe_load(open('config.yaml'))['queue'])")
NUM_GPUS=$(python3 -c "import yaml; print(yaml.safe_load(open('config.yaml'))['num_gpus'])")
GPU_MODE=$(python3 -c "import yaml; print(yaml.safe_load(open('config.yaml'))['gpu_mode'])")
GPU_MPS=$(python3 -c "import yaml; print(yaml.safe_load(open('config.yaml'))['gpu_mps'])")
MEMORY=$(python3 -c "import yaml; print(yaml.safe_load(open('config.yaml'))['memory'])")
JOB_NAME=$(python3 -c "import yaml; print(yaml.safe_load(open('config.yaml'))['job_name'])")
WORK_DIR=$(python3 -c "import yaml; print(yaml.safe_load(open('config.yaml'))['work_dir'])")

# Read training info for display
RUN_NAME=$(python3 -c "import yaml; print(yaml.safe_load(open('config.yaml'))['run_name'])")
MODEL=$(python3 -c "import yaml; print(yaml.safe_load(open('config.yaml'))['model'])")
EPOCHS=$(python3 -c "import yaml; print(yaml.safe_load(open('config.yaml'))['epochs'])")

echo "HPC Configuration:"
echo "  - Job: $JOB_NAME"
echo "  - Queue: $QUEUE"
echo "  - Time: $TIME_LIMIT"
echo "  - CPUs: $NUM_CPUS"
echo "  - GPUs: $NUM_GPUS (mode: $GPU_MODE, mps: $GPU_MPS)"
echo "  - Memory: $MEMORY"
echo ""
echo "Training Configuration:"
echo "  - Run: $RUN_NAME"
echo "  - Model: $MODEL"
echo "  - Epochs: $EPOCHS"
echo "=============================================="
echo ""

# Get script directory
SCRIPT_DIR=$(pwd)

# Create logs directory if needed
mkdir -p logs

# Submit job
echo "Submitting job to LSF..."
bsub -n $NUM_CPUS \
     -W $TIME_LIMIT \
     -q $QUEUE \
     -gpu "num=$NUM_GPUS:mode=$GPU_MODE:mps=$GPU_MPS" \
     -R "rusage[mem=$MEMORY]" \
     -J $JOB_NAME \
     -o logs/output_%J.txt \
     -e logs/error_%J.txt \
     "cd $WORK_DIR && python3 $SCRIPT_DIR/train_model_fixed.py $SCRIPT_DIR/config.yaml"

if [ $? -eq 0 ]; then
    echo ""
    echo "=============================================="
    echo "✅ Job submitted successfully!"
    echo "=============================================="
    echo ""
    echo "Monitor your job with:"
    echo "  bjobs                      # List jobs"
    echo "  tail -f logs/output_*.txt  # Watch output"
    echo ""
    echo "Note: Python will automatically handle job resubmission"
    echo "      when approaching time limit."
else
    echo ""
    echo "❌ Job submission failed!"
    exit 1
fi
