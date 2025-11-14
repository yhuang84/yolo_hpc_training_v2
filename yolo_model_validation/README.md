# YOLO Model Validation

Comprehensive validation tools for trained YOLO models with automatic model discovery and detailed reporting.

## 🎯 Features

- **Automatic Model Discovery**: Searches multiple locations for trained models
- **Interactive Selection**: Choose from available models or use config file
- **Comprehensive Reporting**: Detailed metrics and plots
- **Flexible Configuration**: YAML-based configuration system
- **Path Resolution**: Handles both absolute and relative paths intelligently

## 📁 Files

- `validate_model.sh` - Main bash script with interactive model selection
- `validate_model.py` - Python script for detailed validation
- `val_config.yaml` - Configuration file for validation parameters
- `README.md` - This file

## 🚀 Quick Start

### 1. Basic Usage

```bash
cd yolo_model_validation
bash validate_model.sh
```

The script will:
1. Search for the `runs/detect` directory in multiple locations
2. Show you all available trained models
3. Let you choose a model interactively
4. Run validation and generate reports

### 2. Using Configuration File

Edit `val_config.yaml` to specify your model and parameters:

```yaml
model: "runs/detect/your_experiment/weights/best.pt"
data_yaml: "/path/to/your/train.yaml"
imgsz: 640
batch: 32
device: "0"
```

Then run:

```bash
bash validate_model.sh
```

Press Enter when prompted to use the model from config file.

### 3. Using Python Script Directly

```bash
python validate_model.py --config val_config.yaml
```

Or override the model path:

```bash
python validate_model.py --config val_config.yaml --model /path/to/model.pt
```

## 🔍 Model Discovery

The validation script automatically searches for models in:

1. Current directory: `./runs/detect`
2. Script directory: `yolo_model_validation/runs/detect`
3. Parent directory: `../runs/detect`
4. Grandparent directory: `../../runs/detect`
5. Home directory: `~/runs/detect`
6. HPC paths:
   - `/gpfs_common/share03/scaiproject/yihan_project/yolov12-main/runs/detect`
   - `/share/scaiproject/yihan_project/yolov12-main/runs/detect`

## ⚙️ Configuration Options

### Essential Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model` | Path to model file (.pt) | Required |
| `data_yaml` | Path to dataset YAML | Required |
| `imgsz` | Image size for validation | 640 |
| `batch` | Batch size | 32 |
| `device` | GPU device ID | "0" |

### Validation Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `conf` | Confidence threshold | 0.001 |
| `iou` | IoU threshold for NMS | 0.6 |
| `max_det` | Max detections per image | 300 |
| `split` | Dataset split (train/val/test) | "val" |

### Output Options

| Parameter | Description | Default |
|-----------|-------------|---------|
| `plots` | Generate plots | true |
| `verbose` | Verbose output | true |
| `save_json` | Save results to JSON | false |
| `save_hybrid` | Save hybrid labels | false |

### Performance Options

| Parameter | Description | Default |
|-----------|-------------|---------|
| `rect` | Rectangular validation | false |
| `half` | Use FP16 half-precision | false |
| `dnn` | Use OpenCV DNN backend | false |

## 📊 Output

### Console Output

The validation produces:
- Model information (size, path)
- Validation settings
- Progress bar during validation
- Results summary (mAP, precision, recall)
- Per-class metrics

### Files Generated

1. **Validation Results**: `validation_results/model_name_timestamp_results.txt`
   - Complete validation metrics
   - Configuration used
   - Timestamp and model info

2. **Plots** (if `plots: true`):
   - Confusion matrix
   - PR curves
   - F1 curves
   - Label distributions

## 🔧 Troubleshooting

### Issue: "No runs/detect directory found"

**Solution**: The script searches multiple locations, but if your models are elsewhere:

1. Create a symbolic link:
   ```bash
   ln -s /path/to/your/runs/detect ./runs
   ```

2. Or use absolute path in `val_config.yaml`:
   ```yaml
   model: "/absolute/path/to/model/weights/best.pt"
   ```

### Issue: "Model file not found"

**Solution**:

1. Verify the model path in your config:
   ```bash
   ls -la runs/detect/*/weights/*.pt
   ```

2. Use the interactive selection by running:
   ```bash
   bash validate_model.sh
   ```
   And choosing from available models.

### Issue: "Data YAML not found"

**Solution**: Update the `data_yaml` path in `val_config.yaml`:
```yaml
data_yaml: "/correct/path/to/train.yaml"
```

### Issue: GPU out of memory

**Solution**: Reduce batch size in config:
```yaml
batch: 16  # or 8, or 4
```

Or use half-precision:
```yaml
half: true
```

## 📝 Examples

### Example 1: Validate Latest Model

```bash
cd yolo_model_validation
bash validate_model.sh
# Select [1] for the most recent model
```

### Example 2: Validate Specific Model

Edit `val_config.yaml`:
```yaml
model: "runs/detect/11_13_yolo12n_CBAM_nano_scaled_t4/weights/best.pt"
data_yaml: "/share/scaiproject/yihan_project/yolov12-main/train.yaml"
```

Run:
```bash
bash validate_model.sh
# Press Enter to use config model
```

### Example 3: Batch Validation with Different Thresholds

Create multiple config files:

```bash
# High confidence
cp val_config.yaml val_config_high_conf.yaml
# Edit: conf: 0.5

# Low confidence
cp val_config.yaml val_config_low_conf.yaml
# Edit: conf: 0.001

# Run both
python validate_model.py --config val_config_high_conf.yaml
python validate_model.py --config val_config_low_conf.yaml
```

### Example 4: Multi-GPU Validation

Edit config:
```yaml
device: "0,1,2,3"  # Use 4 GPUs
batch: 128         # Increase batch size
```

## 🎓 Tips

1. **Start with default settings** to establish a baseline
2. **Lower confidence threshold** (0.001) to see all potential detections
3. **Enable plots** to visualize performance per class
4. **Save validation results** for comparison between models
5. **Use interactive mode** when exploring multiple models

## 📚 Additional Resources

- [Ultralytics YOLO Documentation](https://docs.ultralytics.com/)
- [YOLO Validation Guide](https://docs.ultralytics.com/modes/val/)
- [Understanding mAP](https://jonathan-hui.medium.com/map-mean-average-precision-for-object-detection-45c121a31173)

## 🐛 Reporting Issues

If you encounter issues:

1. Check the troubleshooting section above
2. Verify all paths in your config file
3. Ensure the model file exists and is not corrupted
4. Check GPU availability: `nvidia-smi`

## 📄 License

Part of the YOLO HPC Training project.
