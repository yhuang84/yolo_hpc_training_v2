#!/usr/bin/env python3
"""
YOLO Model Validation Script
Validates trained YOLO models with comprehensive reporting and metrics
"""

import os
import sys
import yaml
import argparse
from pathlib import Path
from datetime import datetime
import json


def load_config(config_path):
    """Load validation configuration from YAML file"""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        print(f"❌ Error loading config: {e}")
        sys.exit(1)


def find_model_file(model_path, search_dirs=None):
    """
    Find model file by searching in multiple locations

    Args:
        model_path: Model path from config
        search_dirs: Additional directories to search

    Returns:
        Absolute path to model file if found, None otherwise
    """
    # If absolute path and exists, return it
    if os.path.isabs(model_path) and os.path.exists(model_path):
        return os.path.abspath(model_path)

    # Get script directory
    script_dir = Path(__file__).parent.absolute()

    # Define search paths
    search_paths = [
        model_path,  # As-is
        script_dir / model_path,  # Relative to script
        script_dir.parent / model_path,  # Relative to parent
        Path.cwd() / model_path,  # Relative to current dir
        Path.cwd().parent / model_path,  # Relative to parent of current
    ]

    # Add custom search directories
    if search_dirs:
        for search_dir in search_dirs:
            search_paths.append(Path(search_dir) / model_path)

    # Try each path
    for path in search_paths:
        if Path(path).exists():
            return str(Path(path).absolute())

    return None


def validate_paths(config, args):
    """Validate that all required paths exist"""
    errors = []

    # Check model path
    model_path = args.model or config.get('model')
    if not model_path:
        errors.append("No model path specified in config or arguments")
    else:
        found_model = find_model_file(model_path)
        if not found_model:
            errors.append(f"Model file not found: {model_path}")
            errors.append("Searched in:")
            script_dir = Path(__file__).parent.absolute()
            errors.append(f"  - {model_path}")
            errors.append(f"  - {script_dir / model_path}")
            errors.append(f"  - {script_dir.parent / model_path}")
        else:
            config['model'] = found_model
            print(f"✅ Found model: {found_model}")

    # Check data yaml
    data_yaml = config.get('data_yaml')
    if not data_yaml:
        errors.append("No data_yaml specified in config")
    elif not os.path.exists(data_yaml):
        errors.append(f"Data YAML not found: {data_yaml}")
    else:
        print(f"✅ Found data config: {data_yaml}")

    if errors:
        print("\n❌ Validation errors:")
        for error in errors:
            print(f"   {error}")
        return False

    return True


def run_validation(config, args):
    """Run YOLO validation with the specified configuration"""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("❌ Error: ultralytics package not found")
        print("   Install with: pip install ultralytics")
        sys.exit(1)

    # Load model
    model_path = config['model']
    print(f"\n📦 Loading model: {model_path}")

    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        sys.exit(1)

    print("✅ Model loaded successfully")

    # Get model info
    model_size = os.path.getsize(model_path) / (1024 * 1024)  # MB
    print(f"   Size: {model_size:.2f} MB")

    # Prepare validation arguments
    val_args = {
        'data': config.get('data_yaml'),
        'imgsz': config.get('imgsz', 640),
        'batch': config.get('batch', 32),
        'conf': config.get('conf', 0.001),
        'iou': config.get('iou', 0.6),
        'max_det': config.get('max_det', 300),
        'device': config.get('device', '0'),
        'plots': config.get('plots', True),
        'verbose': config.get('verbose', True),
        'save_json': config.get('save_json', False),
        'save_hybrid': config.get('save_hybrid', False),
        'split': config.get('split', 'val'),
        'rect': config.get('rect', False),
        'half': config.get('half', False),
        'dnn': config.get('dnn', False),
    }

    # Print validation settings
    print("\n🔬 Validation Settings:")
    print(f"   Dataset: {val_args['data']}")
    print(f"   Image size: {val_args['imgsz']}")
    print(f"   Batch size: {val_args['batch']}")
    print(f"   Confidence threshold: {val_args['conf']}")
    print(f"   IoU threshold: {val_args['iou']}")
    print(f"   Device: {val_args['device']}")

    # Run validation
    print("\n🚀 Starting validation...")
    print("=" * 80)

    try:
        results = model.val(**val_args)
    except Exception as e:
        print(f"\n❌ Validation failed: {e}")
        sys.exit(1)

    print("=" * 80)
    print("\n✅ Validation completed successfully!")

    # Print results summary
    print("\n📊 Results Summary:")
    print("=" * 80)

    if hasattr(results, 'box'):
        box_results = results.box
        print(f"   mAP50-95: {box_results.map:.4f}")
        print(f"   mAP50: {box_results.map50:.4f}")
        print(f"   mAP75: {box_results.map75:.4f}")
        print(f"   Precision: {box_results.mp:.4f}")
        print(f"   Recall: {box_results.mr:.4f}")

    # Save results to file
    output_dir = Path(__file__).parent / "validation_results"
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = Path(model_path).parent.parent.name

    results_file = output_dir / f"{model_name}_{timestamp}_results.txt"

    with open(results_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("YOLO Model Validation Results\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Model: {model_path}\n")
        f.write(f"Model Size: {model_size:.2f} MB\n\n")

        f.write("Validation Settings:\n")
        f.write("-" * 80 + "\n")
        for key, value in val_args.items():
            f.write(f"  {key}: {value}\n")
        f.write("\n")

        f.write("Results:\n")
        f.write("-" * 80 + "\n")
        if hasattr(results, 'box'):
            box_results = results.box
            f.write(f"  mAP50-95: {box_results.map:.4f}\n")
            f.write(f"  mAP50: {box_results.map50:.4f}\n")
            f.write(f"  mAP75: {box_results.map75:.4f}\n")
            f.write(f"  Precision: {box_results.mp:.4f}\n")
            f.write(f"  Recall: {box_results.mr:.4f}\n")
        f.write("\n")
        f.write("=" * 80 + "\n")

    print(f"\n💾 Results saved to: {results_file}")
    print("=" * 80)

    return results


def main():
    parser = argparse.ArgumentParser(description="YOLO Model Validation")
    parser.add_argument(
        '--config',
        type=str,
        default='val_config.yaml',
        help='Path to validation config file'
    )
    parser.add_argument(
        '--model',
        type=str,
        help='Override model path from config'
    )

    args = parser.parse_args()

    # Print header
    print("\n" + "=" * 80)
    print("🎯 YOLO Model Validation")
    print("=" * 80 + "\n")

    # Load configuration
    print(f"📋 Loading configuration: {args.config}")
    config = load_config(args.config)
    print("✅ Configuration loaded")

    # Validate paths
    print("\n🔍 Validating paths...")
    if not validate_paths(config, args):
        sys.exit(1)

    # Run validation
    results = run_validation(config, args)

    print("\n🎉 Validation complete!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
