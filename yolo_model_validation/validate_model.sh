#!/bin/bash

# ============================================================================
# YOLO Model Validation Script
# Validates trained YOLO models with comprehensive reporting
# ============================================================================

set -e  # Exit on error

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Configuration
CONFIG_FILE="val_config.yaml"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ============================================================================
# Helper Functions
# ============================================================================

print_header() {
    echo -e "\n${CYAN}=============================================="
    echo -e "${1}"
    echo -e "==============================================${NC}\n"
}

print_success() {
    echo -e "${GREEN}✅ ${1}${NC}"
}

print_error() {
    echo -e "${RED}❌ ${1}${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️  ${1}${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ️  ${1}${NC}"
}

# ============================================================================
# Find runs/detect directory
# ============================================================================

find_runs_directory() {
    local search_paths=(
        "$SCRIPT_DIR/runs/detect"           # In validation directory
        "$SCRIPT_DIR/../runs/detect"        # In parent directory
        "./runs/detect"                      # In current directory
        "../runs/detect"                     # In parent of current
        "$HOME/runs/detect"                  # In home directory
        "/gpfs_common/share03/scaiproject/yihan_project/yolov12-main/runs/detect"  # Absolute HPC path
        "/share/scaiproject/yihan_project/yolov12-main/runs/detect"                # Alternative path
    )

    for path in "${search_paths[@]}"; do
        if [ -d "$path" ]; then
            echo "$path"
            return 0
        fi
    done

    return 1
}

# ============================================================================
# Find trained models
# ============================================================================

find_trained_models() {
    local runs_dir="$1"

    if [ ! -d "$runs_dir" ]; then
        print_error "Runs directory not found: $runs_dir"
        return 1
    fi

    # Find all best.pt files
    local models=($(find "$runs_dir" -name "best.pt" -o -name "last.pt" | sort -r))

    if [ ${#models[@]} -eq 0 ]; then
        print_warning "No trained models found in $runs_dir"
        return 1
    fi

    echo "${models[@]}"
    return 0
}

# ============================================================================
# Interactive model selection
# ============================================================================

select_model_interactive() {
    local models=("$@")

    echo -e "${CYAN}Available trained models:${NC}"
    for i in "${!models[@]}"; do
        local model="${models[$i]}"
        local size=$(du -h "$model" 2>/dev/null | cut -f1)
        local date=$(stat -c %y "$model" 2>/dev/null | cut -d' ' -f1)
        echo -e "  ${GREEN}[$((i+1))]${NC} $model"
        echo -e "      Size: $size, Date: $date"
    done

    echo ""
    read -p "Select model number (1-${#models[@]}) or press Enter to use config: " selection

    if [ -z "$selection" ]; then
        return 1  # Use config
    elif [ "$selection" -ge 1 ] && [ "$selection" -le "${#models[@]}" ]; then
        echo "${models[$((selection-1))]}"
        return 0
    else
        print_error "Invalid selection"
        return 1
    fi
}

# ============================================================================
# Main validation function
# ============================================================================

validate_model() {
    local model_path="$1"
    local config_file="${2:-$CONFIG_FILE}"

    print_header "🎯 YOLO Model Validation"

    # Check if model file exists
    if [ ! -f "$model_path" ]; then
        print_error "Model file not found: $model_path"
        print_info "Searching for available models..."

        # Try to find runs directory
        local runs_dir=$(find_runs_directory)
        if [ $? -eq 0 ]; then
            print_success "Found runs directory: $runs_dir"

            # Find all models
            local models=($(find_trained_models "$runs_dir"))
            if [ $? -eq 0 ]; then
                local selected=$(select_model_interactive "${models[@]}")
                if [ $? -eq 0 ]; then
                    model_path="$selected"
                else
                    print_error "No model selected"
                    exit 1
                fi
            else
                exit 1
            fi
        else
            print_error "Could not find runs/detect directory"
            print_info "Searched in:"
            print_info "  - $SCRIPT_DIR/runs/detect"
            print_info "  - $SCRIPT_DIR/../runs/detect"
            print_info "  - ./runs/detect"
            print_info "  - ../runs/detect"
            print_info ""
            print_info "Please ensure your trained models are in one of these locations"
            print_info "Or update the 'model' path in $config_file"
            exit 1
        fi
    fi

    print_success "Model: $model_path"

    # Get model info
    local model_size=$(du -h "$model_path" 2>/dev/null | cut -f1)
    print_info "Model size: $model_size"

    # Check if config file exists
    if [ ! -f "$config_file" ]; then
        print_error "Configuration file not found: $config_file"
        exit 1
    fi

    print_success "Config: $config_file"

    # Check if Python script exists
    local validate_script="$SCRIPT_DIR/validate_model.py"
    if [ ! -f "$validate_script" ]; then
        print_warning "Python validation script not found, creating it..."
        # The script will be created separately
    fi

    # Run validation
    print_header "🔬 Running Validation"

    # Check if we should use the Python script or direct YOLO command
    if [ -f "$validate_script" ]; then
        print_info "Using validation script: $validate_script"
        python "$validate_script" --config "$config_file" --model "$model_path"
    else
        # Fallback to direct yolo command
        print_info "Using direct YOLO validation"

        # Extract parameters from config (simplified)
        local data_yaml=$(grep "^data_yaml:" "$config_file" | cut -d'"' -f2)
        local imgsz=$(grep "^imgsz:" "$config_file" | awk '{print $2}')
        local batch=$(grep "^batch:" "$config_file" | awk '{print $2}')
        local device=$(grep "^device:" "$config_file" | cut -d'"' -f2)

        # Run YOLO validation
        yolo task=detect mode=val \
            model="$model_path" \
            data="$data_yaml" \
            imgsz=${imgsz:-640} \
            batch=${batch:-32} \
            device="${device:-0}" \
            plots=True \
            verbose=True
    fi

    if [ $? -eq 0 ]; then
        print_header "✅ Validation Complete"
        print_success "Results saved successfully"
    else
        print_header "❌ Validation Failed"
        print_error "Check the logs above for errors"
        exit 1
    fi
}

# ============================================================================
# Main script
# ============================================================================

main() {
    cd "$SCRIPT_DIR"

    # Check if config file exists
    if [ ! -f "$CONFIG_FILE" ]; then
        print_error "Configuration file not found: $CONFIG_FILE"
        print_info "Please create $CONFIG_FILE in $SCRIPT_DIR"
        exit 1
    fi

    # Try to find runs directory first
    print_info "🔍 Searching for latest trained model..."
    echo ""

    local runs_dir=$(find_runs_directory)

    if [ $? -eq 0 ]; then
        print_success "Found runs directory: $runs_dir"

        # Find all models
        local models=($(find_trained_models "$runs_dir"))

        if [ $? -eq 0 ] && [ ${#models[@]} -gt 0 ]; then
            print_header "🔧 Interactive Validation Setup"

            # Show available models
            local selected=$(select_model_interactive "${models[@]}")

            if [ $? -eq 0 ]; then
                # Use selected model
                validate_model "$selected" "$CONFIG_FILE"
            else
                # Use model from config
                print_info "Using model from configuration file..."
                local config_model=$(grep "^model:" "$CONFIG_FILE" | cut -d'"' -f2)

                if [ -z "$config_model" ]; then
                    print_error "No model specified in config file"
                    exit 1
                fi

                # Convert relative path to absolute if needed
                if [[ ! "$config_model" = /* ]]; then
                    # Check if it exists as-is
                    if [ ! -f "$config_model" ]; then
                        # Try relative to script dir
                        if [ -f "$SCRIPT_DIR/$config_model" ]; then
                            config_model="$SCRIPT_DIR/$config_model"
                        # Try relative to parent dir
                        elif [ -f "$SCRIPT_DIR/../$config_model" ]; then
                            config_model="$SCRIPT_DIR/../$config_model"
                        fi
                    fi
                fi

                validate_model "$config_model" "$CONFIG_FILE"
            fi
        else
            print_warning "No trained models found in runs directory"
            print_info "Using model from configuration file..."
            local config_model=$(grep "^model:" "$CONFIG_FILE" | cut -d'"' -f2)
            validate_model "$config_model" "$CONFIG_FILE"
        fi
    else
        print_warning "No runs/detect directory found"
        print_info "Using model from configuration file..."
        local config_model=$(grep "^model:" "$CONFIG_FILE" | cut -d'"' -f2)
        validate_model "$config_model" "$CONFIG_FILE"
    fi
}

# Run main function
main "$@"
