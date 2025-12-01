# 🚀 QUICK START GUIDE

## Installation (3 minutes)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify setup
python test_setup.py

# 3. Run detector
python shoplifting_detector.py --source 0 --device cuda --display
```

---

## Common Commands

### Test with Webcam:
```bash
python shoplifting_detector.py --source 0 --device cuda --display
```

### Test with Video File:
```bash
python shoplifting_detector.py --source video.mp4 --device cuda --display
```

### Save Output:
```bash
python shoplifting_detector.py --source input.mp4 --output output.mp4 --device cuda
```

### Use CPU (No GPU):
```bash
python shoplifting_detector.py --source 0 --device cpu --display
```

### IP Camera Stream:
```bash
python shoplifting_detector.py --source "rtsp://user:pass@ip:port/stream" --device cuda
```
# Basic usage (should be much faster now)
python shoplifting_detector_optimized.py --source "rtsp://admin:123456@172.16.9.101:554/stream1" --device cuda --display

# Even faster processing (smaller resolution)
python shoplifting_detector_optimized.py --source "rtsp://admin:123456@172.16.9.101:554/stream1" --device cuda --display --process-width 640 --process-height 360

# Run object detection less frequently (every 4th frame = faster)
python shoplifting_detector_optimized.py --source "rtsp://admin:123456@172.16.9.101:554/stream1" --device cuda --display --skip-object-frames 3

# Custom display window size
python shoplifting_detector_optimized.py --source "rtsp://admin:123456@172.16.9.101:554/stream1" --device cuda --display --display-width 1920

# Maximum speed (smaller + skip frames + less object detection)
python shoplifting_detector_optimized.py --source "rtsp://admin:123456@172.16.9.101:554/stream1" --device cuda --display --process-width 640 --process-height 360 --skip-frames 1 --skip-object-frames 3

# Basic usage
python shoplifting_detector_v2.py --source "rtsp://admin:123456@172.16.9.101:554/stream1" --device cuda --display

# Faster processing
python shoplifting_detector_v2.py --source "rtsp://admin:123456@172.16.9.101:554/stream1" --device cuda --display --process-width 640 --process-height 360

# With video recording
python shoplifting_detector_v2.py --source "rtsp://admin:123456@172.16.9.101:554/stream1" --device cuda --display --output theft_recording.mp4

For Bag
# Basic usage
python shoplifting_detector_bag_v2.py --source "rtsp://admin:123456@172.16.9.101:554/stream1" --device cuda --display

# Faster processing
python shoplifting_detector_bag_v2.py --source "rtsp://admin:123456@172.16.9.101:554/stream1" --device cuda --display --process-width 640 --process-height 360

# With recording
python shoplifting_detector_bag_v2.py --source "rtsp://admin:123456@172.16.9.101:554/stream1" --device cuda --display --output theft_recording.mp4

---

## What to Expect

### Visual Indicators:
- 🟢 **Green dots**: Body keypoints detected
- 🔵 **Blue lines**: Body skeleton
- 🟡 **Yellow boxes**: Pocket regions (normal)
- 🔴 **Red boxes**: Hand in pocket detected
- 🔶 **Cyan boxes**: Object being held
- 🚨 **RED ALERT**: Potential shoplifting

### Performance (RTX 2050):
- 720p: ~20 FPS
- 480p: ~30 FPS
- 1080p: ~12 FPS

---

## Troubleshooting

### Problem: CUDA out of memory
**Solution**: Use smaller model or CPU
```bash
python shoplifting_detector.py --source 0 --device cpu
```

### Problem: Slow processing
**Solution 1**: Lower resolution (edit code):
```python
frame = cv2.resize(frame, (640, 480))
```

**Solution 2**: Use smaller YOLO model (edit code):
```python
self.pose_model = YOLO("yolo11s-pose.pt")   # Faster
```

### Problem: Models not downloading
**Solution**: Check internet and firewall settings
```bash
# Test manually:
python -c "from ultralytics import YOLO; YOLO('yolo11m.pt')"
```

### Problem: Too many false alerts
**Solution**: Increase threshold (edit code):
```python
self.alert_threshold = 30  # Default is 15
```

---

## File Structure

```
your_project/
├── shoplifting_detector.py  ← Main script
├── test_setup.py            ← Verify installation
├── requirements.txt         ← Dependencies
├── SETUP_GUIDE.md          ← Full documentation
└── QUICK_START.md          ← This file
```

---

## Key Parameters to Tune

In `shoplifting_detector.py`, adjust:

```python
# Sensitivity
self.confidence_threshold = 0.5     # 0.3-0.7 (lower = more detections)

# Alert timing
self.alert_threshold = 15           # 10-30 frames (lower = faster alert)
self.alert_cooldown = 5.0          # 3-10 seconds between alerts
```

---

## Next Steps

1. ✅ Run `test_setup.py` to verify installation
2. ✅ Test with webcam: `--source 0`
3. ✅ Test with sample video
4. ✅ Adjust sensitivity if needed
5. ✅ Deploy to IP cameras

---

## Support

- Check `SETUP_GUIDE.md` for detailed documentation
- Test CUDA: `python -c "import torch; print(torch.cuda.is_available())"`
- Check GPU: `nvidia-smi`

**Press 'q' to quit the detector**

Good luck! 🎯
