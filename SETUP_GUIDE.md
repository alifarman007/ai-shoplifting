# Shoplifting Detection System - Setup Guide

## 📋 Overview
This system detects potential shoplifting behavior by tracking:
1. **Object holding** - Detects when a person picks up an item
2. **Hand-in-pocket movement** - Tracks if the hand moves into pocket region
3. **Alert generation** - Flags suspicious behavior patterns

---

## 🔧 Installation Steps

### 1. System Requirements
- **GPU**: RTX 2050 or better (CUDA-capable)
- **RAM**: 8GB minimum, 16GB recommended
- **Python**: 3.8 or higher
- **OS**: Windows/Linux/Mac

### 2. Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install required packages
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install ultralytics opencv-python numpy

# Verify CUDA is available
python -c "import torch; print('CUDA Available:', torch.cuda.is_available())"
```

### 3. Download YOLO Models

The models will be downloaded automatically on first run, but you can pre-download:

```bash
# In Python
from ultralytics import YOLO

# Download models (they'll be cached)
YOLO("yolo11m-pose.pt")  # Pose detection model (~44MB)
YOLO("yolo11m.pt")       # Object detection model (~40MB)
```

Or download manually:
- Place `yolo11m-pose.pt` in the same folder as the script
- Place `yolo11m.pt` in the same folder as the script

---

## 🚀 Usage

### Basic Usage

#### Test with Webcam:
```bash
python shoplifting_detector.py --source 0 --device cuda --display
```

#### Test with Video File:
```bash
python shoplifting_detector.py --source path/to/video.mp4 --device cuda --display
```

#### Save Output Video:
```bash
python shoplifting_detector.py --source input.mp4 --device cuda --output output.mp4 --display
```

#### For CPU (if no GPU):
```bash
python shoplifting_detector.py --source 0 --device cpu --display
```

### Command-Line Arguments

| Argument | Description | Default | Example |
|----------|-------------|---------|---------|
| `--source` | Video source (0=webcam, or file path) | `"0"` | `--source video.mp4` |
| `--device` | Computation device | `"cuda"` | `--device cpu` |
| `--output` | Output video path (optional) | `None` | `--output result.mp4` |
| `--display` | Show video window | Flag | `--display` |

---

## 🎯 How It Works

### Detection Pipeline:

```
Frame Input
    ↓
[YOLOv11-pose] → Detect person & keypoints
    ↓
[Pocket Region Detection] → Estimate pocket areas from hip keypoints
    ↓
[YOLOv11 Object Detection] → Detect objects near hands
    ↓
[State Machine]
    ├─ Is person holding object? → YES → Set flag
    ├─ Is hand in pocket? → YES
    ├─ Was object held before? → YES
    └─ Alert Counter > Threshold? → ALERT!
    ↓
Output with Visualization + Alerts
```

### Key Features:

1. **Pose Detection**: Tracks 17 body keypoints including wrists and hips
2. **Dynamic Pocket Regions**: Automatically estimates pocket locations based on hip positions
3. **Object Tracking**: Detects when objects are near hands
4. **State Management**: Tracks each person's behavior over time
5. **Alert System**: Triggers alerts only when suspicious pattern is confirmed

---

## 🎨 Visual Indicators

When running, you'll see:

- **Green dots**: Detected body keypoints
- **Blue lines**: Body skeleton
- **Yellow boxes**: Estimated pocket regions (normal)
- **Red boxes**: Pocket regions when hand is inside
- **Cyan boxes**: Detected objects near hands
- **Red border + "ALERT"**: Potential shoplifting detected

---

## ⚙️ Configuration & Tuning

### Adjust Sensitivity

Edit these parameters in `shoplifting_detector.py`:

```python
class ShopliftingDetector:
    def __init__(self, device='cuda', confidence_threshold=0.5):
        # Keypoint confidence threshold (0.0-1.0)
        self.confidence_threshold = 0.5  # Lower = more detections but less accurate
        
        # Alert parameters
        self.alert_threshold = 15        # Frames before alert (lower = faster alert)
        self.alert_cooldown = 5.0        # Seconds between alerts
```

**Recommendations:**
- **Busy stores**: Increase `alert_threshold` to 20-30 to reduce false positives
- **High security areas**: Decrease to 10-15 for faster detection
- **Noisy cameras**: Increase `confidence_threshold` to 0.6-0.7

---

## 🐛 Troubleshooting

### Issue: "CUDA out of memory"

**Solution 1**: Reduce video resolution
```python
# Add this after reading frame
frame = cv2.resize(frame, (640, 480))
```

**Solution 2**: Use CPU
```bash
python shoplifting_detector.py --source 0 --device cpu
```

### Issue: Low FPS / Slow Processing

**For RTX 2050 GPU:**
- Expected FPS: 15-25 fps at 720p
- Expected FPS: 25-35 fps at 480p

**Optimization tips:**
```python
# Reduce model size (faster but less accurate)
self.pose_model = YOLO("yolo11s-pose.pt")   # Small model
self.object_model = YOLO("yolo11s.pt")      # Small model
```

### Issue: Models not downloading

**Manual download:**
```bash
# Download from Ultralytics
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m-pose.pt
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt
```

### Issue: False Positives

**Tune detection:**
1. Increase `alert_threshold` (more frames needed)
2. Adjust pocket region size in `detect_pocket_region()`:
```python
pocket_size = hip_width * 0.3  # Make smaller (was 0.4)
```

---

## 📊 Performance Benchmarks

### RTX 2050 (4GB VRAM):
- **720p video**: ~20 FPS
- **480p video**: ~30 FPS
- **1080p video**: ~12 FPS

### CPU (Intel i5/i7):
- **720p video**: ~3-5 FPS
- **480p video**: ~5-8 FPS

---

## 🔄 Integration with IP Cameras

### RTSP Stream:
```bash
python shoplifting_detector.py --source "rtsp://username:password@ip:port/stream" --device cuda
```

### HTTP Stream:
```bash
python shoplifting_detector.py --source "http://ip:port/video" --device cuda
```

### Multiple Cameras (Advanced):
Create a script to run multiple instances:
```python
# multi_camera.py
import subprocess

cameras = [
    "rtsp://camera1/stream",
    "rtsp://camera2/stream",
]

for cam in cameras:
    subprocess.Popen([
        "python", "shoplifting_detector.py",
        "--source", cam,
        "--device", "cuda"
    ])
```

---

## 📈 Next Steps & Improvements

### Short-term:
1. Add person re-identification for better tracking
2. Implement proper object tracking (SORT/DeepSORT)
3. Add logging system for alerts
4. Create web dashboard for monitoring

### Long-term:
1. Train custom action recognition model
2. Add temporal action detection (ActionFormer)
3. Implement alert notification system (email/SMS)
4. Add database for incident recording

---

## 📝 Notes

- **Privacy**: Ensure compliance with local surveillance laws
- **Accuracy**: System provides indicators, not definitive proof
- **Testing**: Test thoroughly before deployment
- **False Positives**: Normal pocket-reaching behavior may trigger alerts

---

## 🆘 Support

If you encounter issues:

1. Check CUDA installation: `nvidia-smi`
2. Verify Python packages: `pip list`
3. Test with sample video first before using live cameras
4. Check console output for error messages

---

## 📄 File Structure

```
project/
├── shoplifting_detector.py    # Main detection script
├── yolo11m-pose.pt           # Pose detection model (auto-downloaded)
├── yolo11m.pt                # Object detection model (auto-downloaded)
├── test_video.mp4            # Test video (optional)
└── README.md                 # This file
```

---

**Good luck with your shoplifting detection project!** 🎯
