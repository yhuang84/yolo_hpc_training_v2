#!/usr/bin/env python3
"""
HPC YOLO Training Script - Multi-GPU Fixed Version with Reliable Auto-Resubmit
Properly handles signal interruption and ensures next job submission
Author: Fixed Auto-Resubmit Version
Date: 2025-11-11
"""

import os
import sys
import yaml

# CRITICAL: Set CUDA_VISIBLE_DEVICES BEFORE importing torch
# PyTorch caches CUDA device info at import time, so this must be done first
def _setup_cuda_devices_early():
    """Set up CUDA devices before torch import based on config"""
    config_file = sys.argv[1] if len(sys.argv) > 1 else 'config.yaml'
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        device_str = str(config.get('device', '0'))
        if device_str.lower() != 'cpu':
            os.environ["CUDA_VISIBLE_DEVICES"] = device_str
    except Exception:
        pass  # If config can't be read, let torch use defaults

_setup_cuda_devices_early()

import torch
from ultralytics import YOLO
from pathlib import Path
import time
import subprocess
import threading
import signal
import atexit

# Global variables for job submission tracking
next_job_submitted = False
submit_lock = threading.Lock()
timer_thread = None


def parse_time_limit(time_str):
    """Parse the LSF time limit string into seconds"""
    try:
        parts = time_str.split(':')
        if len(parts) == 2:
            hours = int(parts[0])
            minutes = int(parts[1])
            return (hours * 60 + minutes) * 60
        return None
    except:
        return None


def load_config(config_path='config.yaml'):
    """Load unified configuration from a YAML file"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        print(f"❌ Configuration file not found: {config_path}")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"❌ Error parsing YAML file: {e}")
        sys.exit(1)


def setup_environment():
    """Configure environment variables for HPC training"""
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ["ULTRALYTICS_OFFLINE"] = "True"
    os.environ["WANDB_MODE"] = "disabled"
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)


def read_actual_epoch(results_csv_path):
    """Read the number of completed epochs from results.csv"""
    try:
        if not results_csv_path.exists():
            return None
        
        with open(results_csv_path, 'r') as f:
            lines = f.readlines()
            if len(lines) > 1:
                last_line = lines[-1].strip()
                if last_line:
                    epoch_str = last_line.split(',')[0].strip()
                    return int(epoch_str)
        return None
    except Exception as e:
        return None


def submit_next_job(script_dir, config):
    """Submit the next job - thread-safe version"""
    global next_job_submitted
    
    with submit_lock:
        if next_job_submitted:
            return None
        
        try:
            current_job_id = os.environ.get('LSB_JOBID', 'unknown')
            
            # Get GPU configuration
            num_cpus = config.get('num_cpus', 4)
            num_gpus = config.get('num_gpus', 1)
            total_cores = num_cpus + num_gpus
            gpu_mode = config.get('gpu_mode', 'shared')
            gpu_mps = config.get('gpu_mps', 'no')
            
            # Get config file path from command line argument or use default
            config_file = sys.argv[1] if len(sys.argv) > 1 else 'config.yaml'
            
            # Handle absolute vs relative paths
            if os.path.isabs(config_file):
                config_path = config_file
            else:
                config_path = f"{script_dir}/{config_file}"
            
            submit_script = f"""#!/bin/bash
#BSUB -n {total_cores}
#BSUB -W {config.get('time_limit', '1:00')}
#BSUB -q {config.get('queue', 'short_gpu')}
#BSUB -gpu "num={num_gpus}:mode={gpu_mode}:mps={gpu_mps}"
#BSUB -R "rusage[mem={config.get('memory', '40GB')}]"
#BSUB -J {config.get('job_name', 'yolo_training')}
#BSUB -o {config.get('output_log', 'logs/output_%J.txt')}
#BSUB -e {config.get('error_log', 'logs/error_%J.txt')}

echo "=========================================="
echo "🔄 Continuation Job - Previous: {current_job_id}"
echo "🔄 Current Job ID: $LSB_JOBID"
echo "🔄 Start: $(date)"
echo "=========================================="

cd "{config.get('work_dir', '/share/scaiproject/yihan_project/yolov12-main')}" || exit 1

python3 "{script_dir}/train_model_fixed.py" "{config_path}"

echo "=========================================="
echo "✅ End: $(date)"
echo "=========================================="
"""
            
            result = subprocess.run(
                ['bsub'],
                input=submit_script,
                capture_output=True,
                text=True
            )
            
            if result.returncode == 0:
                output = result.stdout
                if 'Job <' in output:
                    job_id = output.split('Job <')[1].split('>')[0]
                    next_job_submitted = True
                    return job_id
            
            return None
            
        except Exception as e:
            print(f"⚠️  Failed to submit next job: {e}")
            return None


def emergency_submit_handler(script_dir, config):
    """Emergency job submission when process is being terminated"""
    global next_job_submitted
    
    if not next_job_submitted:
        print(f"\n{'='*90}")
        print(f"⚠️  EMERGENCY SUBMIT - Process being terminated!")
        print(f"{'='*90}")
        
        job_id = submit_next_job(script_dir, config)
        
        if job_id:
            print(f"✅ Emergency job submitted: {job_id}")
        else:
            print(f"❌ Failed to submit emergency job")
        
        print(f"{'='*90}\n")


def signal_handler(signum, frame, script_dir, config):
    """Handle termination signals"""
    print(f"\n⚠️  Received signal {signum} (SIGTERM/SIGINT)")
    emergency_submit_handler(script_dir, config)
    sys.exit(0)


def start_resubmit_timer(time_limit_seconds, resubmit_before, script_dir, config):
    """Start a timer to submit the next job N seconds before the end"""
    global timer_thread
    
    submit_time = time_limit_seconds - resubmit_before
    
    print(f"⏰ Auto-resubmit enabled")
    print(f"   Will submit next job at {submit_time}s ({submit_time/60:.1f} min)")
    print(f"   Resubmit before end: {resubmit_before}s")
    print(f"   Emergency handlers registered\n")
    
    def submit_at_time():
        """Scheduled job submission"""
        time.sleep(submit_time)
        
        print(f"\n{'='*90}")
        print(f"⏰ SCHEDULED SUBMIT TIME REACHED")
        print(f"{'='*90}")
        print(f"   Submitting continuation job now...")
        
        job_id = submit_next_job(script_dir, config)
        
        if job_id:
            print(f"✅ Next job submitted: {job_id}")
            print(f"   Current job will be killed by LSF in ~{resubmit_before}s")
        else:
            print(f"⚠️  Failed to submit next job")
        
        print(f"{'='*90}\n")
    
    # Register signal handlers for emergency submission
    signal.signal(signal.SIGTERM, lambda s, f: signal_handler(s, f, script_dir, config))
    signal.signal(signal.SIGINT, lambda s, f: signal_handler(s, f, script_dir, config))
    
    # Register atexit handler as last resort
    atexit.register(emergency_submit_handler, script_dir, config)
    
    # Start timer thread (NOT daemon - we want it to complete)
    timer_thread = threading.Thread(target=submit_at_time, daemon=False)
    timer_thread.start()
    
    return timer_thread


def print_system_info(config, effective_device):
    """Print system and configuration information"""
    print("\n" + "="*90)
    print("🚀 YOLO HPC Training - Multi-GPU Version with Reliable Auto-Resubmit")
    print("="*90)
    print(f"GPU Available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"GPU Count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"Using Device(s): {effective_device}")
    
    print(f"\n📊 Training Configuration:")
    print(f"  - Model: {config['model']}")
    print(f"  - Epochs: {config['epochs']}")
    print(f"  - Batch Size: {config['batch_size']}")
    
    time_limit_str = config.get('time_limit', '1:00')
    time_limit_seconds = parse_time_limit(time_limit_str)
    resubmit_before = config.get('resubmit_before_end', 120)
    
    if time_limit_seconds:
        print(f"\n⏰ Time Configuration:")
        print(f"  - LSF Walltime: {time_limit_seconds}s ({time_limit_seconds/60:.0f} min)")
        print(f"  - Submit next job before: {resubmit_before}s")
        print(f"  - Training time: ~{(time_limit_seconds - resubmit_before)/60:.1f} min")
    
    print("="*90 + "\n")


def train_yolo(config):
    """Train YOLO model - Multi-GPU Fixed Version"""
    
    setup_environment()

    # GPU setup - CUDA_VISIBLE_DEVICES was already set before torch import
    # Now we just need to determine the effective device indices for YOLO
    requested = str(config.get('device', '0'))

    # Parse device string (e.g., "0", "0,1", "0,1,2,3")
    if requested.lower() == 'cpu':
        effective_device = 'cpu'
    elif ',' in requested:
        # Multiple GPUs - use 0-indexed after CUDA_VISIBLE_DEVICES remapping
        requested_ids = [d.strip() for d in requested.split(',') if d.strip()]
        effective_device = ','.join(str(i) for i in range(len(requested_ids)))
    else:
        # Single GPU
        effective_device = "0"
    
    # Get script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    print_system_info(config, effective_device)
    
    # Find checkpoint
    project_path = Path(config['project'])
    run_name = config['run_name']
    
    if project_path.exists():
        matching_dirs = sorted(
            [d for d in project_path.glob(f"{run_name}*") if d.is_dir()],
            key=lambda x: x.stat().st_mtime,
            reverse=True
        )
        if matching_dirs:
            latest_run_dir = matching_dirs[0]
            checkpoint_path = latest_run_dir / "weights" / "last.pt"
            print(f"🔍 Found {len(matching_dirs)} run(s), using: {latest_run_dir.name}\n")
        else:
            checkpoint_path = project_path / run_name / "weights" / "last.pt"
            print(f"📂 No existing runs\n")
    else:
        checkpoint_path = project_path / run_name / "weights" / "last.pt"
        print(f"📂 Creating new project\n")
    
    # Check if training is complete
    if checkpoint_path.exists():
        results_csv = checkpoint_path.parent.parent / "results.csv"
        actual_epoch = read_actual_epoch(results_csv)
        
        if actual_epoch is not None:
            print(f"📊 Progress: {actual_epoch}/{config['epochs']} epochs completed")
            
            if actual_epoch >= config['epochs']:
                print(f"✅ Training complete!\n")
                sys.exit(0)
            else:
                print(f"   Remaining: {config['epochs'] - actual_epoch} epochs\n")
    
    # Load model
    if checkpoint_path.exists():
        print(f"📊 Resuming from: {checkpoint_path.name}\n")
        model = YOLO(str(checkpoint_path))
        use_resume = True
    else:
        print(f"🆕 Starting new training: {config['model']}\n")
        model = YOLO(config['model'])
        use_resume = False
    
    # Setup auto-resubmit timer
    timer = None
    if config.get('auto_resubmit', True):
        time_limit_str = config.get('time_limit', '1:00')
        time_limit_seconds = parse_time_limit(time_limit_str)
        resubmit_before = config.get('resubmit_before_end', 120)
        
        if time_limit_seconds:
            timer = start_resubmit_timer(time_limit_seconds, resubmit_before, script_dir, config)
    
    # Training arguments
    train_kwargs = {
        'data': config['data_yaml'],
        'epochs': config['epochs'],
        'imgsz': config['image_size'],
        'batch': config['batch_size'],
        'cache': config['cache'],
        'device': effective_device,
        'project': config['project'],
        'name': config['run_name'],
        'exist_ok': True,
        'patience': config.get('patience', 50),
        'save': True,
        'save_period': config.get('save_period', 10),
        'close_mosaic': config.get('close_mosaic', 10),
        'val': config.get('val', True),
    }
    
    if use_resume:
        train_kwargs['resume'] = True
    
    # Start training
    print("="*90)
    print("🏋️  STARTING TRAINING")
    print("="*90)
    print(f"Device: {effective_device} (CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')})")
    print("="*90)
    print()
    
    try:
        results = model.train(**train_kwargs)   
        
        print("\n" + "="*90)
        print("✅ TRAINING COMPLETED")
        print("="*90)
        print(f"Results: {config['project']}/{config['run_name']}\n")
        
        # Wait for timer thread to complete if it's still running
        if timer and timer.is_alive():
            print("Waiting for resubmit timer to complete...")
            timer.join(timeout=5)
        
        return results
        
    except Exception as e:
        print(f"\n{'='*90}")
        print(f"⚠️  TRAINING INTERRUPTED")
        print(f"{'='*90}")
        print(f"Reason: {e}")
        print(f"Last checkpoint saved")
        print(f"{'='*90}\n")
        raise


if __name__ == "__main__":
    config_file = sys.argv[1] if len(sys.argv) > 1 else 'config.yaml'
    
    print("="*90)
    print("📖 YOLO HPC Training - Multi-GPU with Reliable Auto-Resubmit")
    print("="*90)
    print(f"Config: {config_file}")
    print(f"Job ID: {os.environ.get('LSB_JOBID', 'unknown')}")
    print("="*90)
    
    config = load_config(config_file)
    train_yolo(config)
