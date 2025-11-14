#!/bin/bash

# ============================================================================
# YOLO Model Validation Script
# Run validation on a trained model to evaluate performance
# ============================================================================

set -e  # Exit on error

echo "=============================================="
echo "🔍 YOLO Model Validation"
echo "=============================================="

# Default values (can be overridden by command line arguments)
MODEL="${1:-v11fire.pt}"
DATA="${2:-firevalidate.yaml}"
IMGSZ="${3:-640}"

# Get the work directory from config if it exists
if [ -f "config.yaml" ]; then
    WORK_DIR=$(python3 -c "import yaml; print(yaml.safe_load(open('config.yaml'))['work_dir'])" 2>/dev/null || echo ".")
else
    WORK_DIR="."
fi

echo "Validation Configuration:"
echo "  - Model: $MODEL"
echo "  - Data Config: $DATA"
echo "  - Image Size: $IMGSZ"
echo "  - Working Directory: $WORK_DIR"
echo "=============================================="
echo ""

# Change to work directory
cd "$WORK_DIR"

# Check if model file exists
if [ ! -f "$MODEL" ]; then
    echo "⚠️  Warning: Model file '$MODEL' not found in current directory"
    echo "   Current directory: $(pwd)"
    echo "   Please ensure the model file path is correct"
    echo ""
fi

# Check if data yaml exists
if [ ! -f "$DATA" ]; then
    echo "⚠️  Warning: Data config '$DATA' not found in current directory"
    echo "   Current directory: $(pwd)"
    echo "   Please ensure the data yaml file path is correct"
    echo ""
fi

# Run validation
echo "🚀 Starting validation..."
echo ""

yolo detect val model="$MODEL" data="$DATA" imgsz="$IMGSZ"

if [ $? -eq 0 ]; then
    echo ""
    echo "=============================================="
    echo "✅ Validation completed successfully!"
    echo "=============================================="
    echo ""
    echo "Results should be saved in the runs/detect folder"
else
    echo ""
    echo "❌ Validation failed!"
    exit 1
fi
