#!/bin/bash

# ============================================================================
# HPC YOLO Training Monitor
# Automatically follows job output logs and transitions to continuation jobs
# ============================================================================

set -e

# Configuration
JOB_NAME="yolo_training"
LOG_DIR="logs"
CHECK_INTERVAL=5  # Seconds between checks for new jobs

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# ============================================================================
# Helper Functions
# ============================================================================

print_header() {
    echo -e "${CYAN}=============================================="
    echo -e "$1"
    echo -e "==============================================${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ️  $1${NC}"
}

print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

get_job_info() {
    local job_id=$1
    bjobs -noheader $job_id 2>/dev/null || echo ""
}

format_time() {
    date '+%Y-%m-%d %H:%M:%S'
}

get_active_jobs() {
    bjobs -J "$JOB_NAME" -noheader 2>/dev/null | awk '{print $1}' || echo ""
}

get_latest_job_id() {
    local jobs=$(get_active_jobs)
    if [ -z "$jobs" ]; then
        echo ""
    else
        echo "$jobs" | sort -n | tail -1
    fi
}

display_job_info() {
    local job_id=$1
    local job_info=$(get_job_info $job_id)
    
    if [ -z "$job_info" ]; then
        print_error "Job $job_id not found"
        return 1
    fi
    
    local status=$(echo "$job_info" | awk '{print $3}')
    local queue=$(echo "$job_info" | awk '{print $4}')
    local exec_host=$(echo "$job_info" | awk '{print $6}')
    
    echo ""
    print_header "📊 Job Information"
    echo -e "${CYAN}Job ID:${NC}       $job_id"
    echo -e "${CYAN}Job Name:${NC}     $JOB_NAME"
    echo -e "${CYAN}Status:${NC}       $status"
    echo -e "${CYAN}Queue:${NC}        $queue"
    echo -e "${CYAN}Host:${NC}         $exec_host"
    echo -e "${CYAN}Time:${NC}         $(format_time)"
    echo -e "${CYAN}Log File:${NC}     $LOG_DIR/output_${job_id}.txt"
    echo ""
}

# ============================================================================
# Main Monitoring Function
# ============================================================================

monitor_job() {
    local current_job_id=$1
    local log_file="$LOG_DIR/output_${current_job_id}.txt"
    
    # Display job info
    display_job_info $current_job_id
    
    # Check if log file exists
    if [ ! -f "$log_file" ]; then
        print_warning "Log file not found yet: $log_file"
        print_info "Waiting for log file to be created..."
        
        # Wait for log file to appear (max 60 seconds)
        local wait_count=0
        while [ ! -f "$log_file" ] && [ $wait_count -lt 12 ]; do
            sleep 5
            wait_count=$((wait_count + 1))
        done
        
        if [ ! -f "$log_file" ]; then
            print_error "Log file did not appear after 60 seconds"
            return 1
        fi
    fi
    
    print_success "Monitoring job $current_job_id"
    print_info "Press Ctrl+C to stop monitoring"
    echo ""
    echo -e "${YELLOW}----------------------------------------${NC}"
    echo ""
    
    # Start tailing the log file
    tail -f "$log_file" 2>/dev/null &
    local tail_pid=$!
    
    # Monitor for job completion and new job submission
    while true; do
        sleep $CHECK_INTERVAL
        
        # Check if current job still exists
        local job_info=$(get_job_info $current_job_id)
        
        if [ -z "$job_info" ]; then
            # Job finished, look for continuation job
            print_warning "Job $current_job_id has finished"
            
            # Kill the tail process
            kill $tail_pid 2>/dev/null
            wait $tail_pid 2>/dev/null
            
            # Check for continuation job
            print_info "Checking for continuation job..."
            sleep 2
            
            local new_job_id=$(get_latest_job_id)
            
            if [ -z "$new_job_id" ]; then
                print_info "No active jobs found. Training may be complete."
                echo ""
                print_header "🎉 Monitoring Complete"
                return 0
            elif [ "$new_job_id" != "$current_job_id" ]; then
                print_success "Found continuation job: $new_job_id"
                echo ""
                echo -e "${YELLOW}========================================${NC}"
                echo -e "${YELLOW}🔄 Transitioning to Job $new_job_id${NC}"
                echo -e "${YELLOW}========================================${NC}"
                echo ""
                sleep 2
                
                # Recursively monitor the new job
                monitor_job $new_job_id
                return $?
            else
                print_info "No new job found. Training complete."
                echo ""
                print_header "🎉 Monitoring Complete"
                return 0
            fi
        fi
    done
}

# ============================================================================
# Main Script
# ============================================================================

clear

print_header "🔍 HPC YOLO Training Monitor"
echo ""
print_info "Job Name: $JOB_NAME"
print_info "Log Directory: $LOG_DIR"
echo ""

# Check if log directory exists
if [ ! -d "$LOG_DIR" ]; then
    print_error "Log directory not found: $LOG_DIR"
    exit 1
fi

# Get active jobs
print_info "Searching for active training jobs..."
CURRENT_JOB=$(get_latest_job_id)

if [ -z "$CURRENT_JOB" ]; then
    print_error "No active jobs found with name: $JOB_NAME"
    echo ""
    print_info "Please submit a job first using:"
    echo "  bash start_training.sh"
    exit 1
fi

# Start monitoring
monitor_job $CURRENT_JOB

# Cleanup
echo ""
print_success "Monitor exited cleanly"
echo ""
