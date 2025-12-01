# 🌡️ CROWD DETECTION SYSTEM - User Guide

## 📋 Overview

This system detects crowd density using real-time person counting and heat mapping:
- **WARNING**: 2+ people detected → Crowd growing
- **CRITICAL ALERT**: 5+ people detected → High crowd density

---

## 🚀 Quick Start

### Basic Usage:

```bash
# Run with webcam (default thresholds: 2 warning, 5 alert)
python crowd_detector.py --source 0 --device cuda --display

# Custom thresholds
python crowd_detector.py --source 0 --device cuda --warning 3 --alert 7 --display

# With video file
python crowd_detector.py --source video.mp4 --device cuda --display

# Save output video
python crowd_detector.py --source input.mp4 --output crowd_analysis.mp4 --device cuda
```

---

## 🎯 Command-Line Arguments

| Argument | Description | Default | Example |
|----------|-------------|---------|---------|
| `--source` | Video source (0=webcam or file path) | `"0"` | `--source video.mp4` |
| `--device` | Device ('cuda' or 'cpu') | `"cuda"` | `--device cpu` |
| `--alert` | Person count for CRITICAL alert | `5` | `--alert 10` |
| `--warning` | Person count for WARNING | `2` | `--warning 3` |
| `--output` | Output video path | `None` | `--output out.mp4` |
| `--no-heatmap` | Disable heat map overlay | Flag | `--no-heatmap` |
| `--display` | Show video window | Flag | `--display` |

---

## 🎨 Visual Indicators

### Status Panel (Top):
```
┌────────────────────────────────────────────────┐
│ STATUS: NORMAL/WARNING/CRITICAL                │
│ PEOPLE COUNT: X                                │
│ Warning: 2  |  Alert: 5    Today's Peak: X     │
└────────────────────────────────────────────────┘
```

### Color Coding:

| Status | Color | Count | Meaning |
|--------|-------|-------|---------|
| NORMAL | 🟢 Green | 0-1 | Safe, low density |
| WARNING | 🟠 Orange | 2-4 | Crowd growing, monitor |
| CRITICAL | 🔴 Red | 5+ | High density, take action |

### Heat Map:
- **Blue/Green**: Low activity areas
- **Yellow**: Medium activity
- **Red**: High activity/crowd concentration

---

## 📊 Features

### 1. **Person Detection**
- Detects all people in frame
- Draws bounding boxes with person numbers (P1, P2, P3...)
- Shows center point for each person

### 2. **Heat Mapping**
- Real-time heat map overlay
- Shows crowd concentration areas
- Decays over time (shows recent activity)

### 3. **Alert System**
- **WARNING** (2+ people): Orange banner, monitoring mode
- **CRITICAL** (5+ people): Red banner, high density alert

### 4. **Statistics Tracking**
- Current person count
- Average count (last 30 frames)
- Today's peak count
- Total critical alerts
- Total warnings

---

## 🎮 Keyboard Controls

While running:

| Key | Action |
|-----|--------|
| `q` | Quit the program |
| `s` | Save screenshot |
| `r` | Reset statistics (peak count, events) |

---

## 🔧 Configuration Examples

### **Small Store** (Low capacity):
```bash
python crowd_detector.py --source 0 --device cuda --warning 2 --alert 4 --display
```

### **Medium Store**:
```bash
python crowd_detector.py --source 0 --device cuda --warning 3 --alert 7 --display
```

### **Large Store/Mall**:
```bash
python crowd_detector.py --source 0 --device cuda --warning 10 --alert 20 --display
```

### **Event Venue**:
```bash
python crowd_detector.py --source 0 --device cuda --warning 20 --alert 50 --display
```

### **Disable Heat Map** (Faster processing):
```bash
python crowd_detector.py --source 0 --device cuda --no-heatmap --display
```

---

## 📈 Performance

### RTX 2050 GPU:
- **With heat map**: 18-22 FPS @ 720p
- **Without heat map**: 25-30 FPS @ 720p

### CPU Mode:
- **With heat map**: 3-5 FPS @ 720p
- **Without heat map**: 5-8 FPS @ 720p

---

## 🎯 Use Cases

### 1. **Retail Store Monitoring**
```bash
# Alert when more than 5 customers in small area
python crowd_detector.py --source 0 --warning 3 --alert 5 --device cuda --display
```

**Benefits:**
- Monitor customer flow
- Prevent overcrowding
- Optimize staff allocation

### 2. **Queue Management**
```bash
# Detect long queues
python crowd_detector.py --source 0 --warning 4 --alert 8 --device cuda --display
```

**Benefits:**
- Open more counters when needed
- Improve customer experience
- Track peak hours

### 3. **Social Distancing**
```bash
# Alert when gathering exceeds safe limit
python crowd_detector.py --source 0 --warning 2 --alert 5 --device cuda --display
```

**Benefits:**
- Maintain safe distances
- Compliance monitoring
- Health and safety

### 4. **Event Management**
```bash
# Large venue monitoring
python crowd_detector.py --source 0 --warning 30 --alert 50 --device cuda --display
```

**Benefits:**
- Crowd control
- Safety management
- Capacity compliance

---

## 📊 Console Output Examples

### Normal Operation:
```
[INFO] Frame 150 | FPS: 22.3 | Current: 1 | Avg: 1.2
[INFO] Frame 180 | FPS: 22.5 | Current: 3 | Avg: 2.1
```

### Warning Alert:
```
======================================================================
⚠️  [WARNING] 2024-11-15 14:23:45
======================================================================
   Crowd growing: 3 people detected
   Warning threshold: 2 people
======================================================================
```

### Critical Alert:
```
======================================================================
🚨 [CRITICAL ALERT] 2024-11-15 14:25:12
======================================================================
   CROWD ALERT: 6 people detected!
   Alert threshold: 5 people
   Action required: Monitor crowd density
======================================================================
```

### Final Statistics:
```
======================================================================
FINAL STATISTICS
======================================================================
Total frames processed: 1500
Processing time: 68.45s
Average FPS: 21.91
Peak crowd count: 8 people
Average crowd count: 3.45 people
Critical alerts: 5
Warnings: 12
======================================================================
```

---

## 🎨 Screen Layout

```
┌─────────────────────────────────────────────────────────┐
│  STATUS PANEL                                           │
│  ┌────────────────────────────────────────────────┐    │
│  │ STATUS: CRITICAL                               │    │
│  │ PEOPLE COUNT: 6                                │    │
│  │ Warning: 2  |  Alert: 5    Today's Peak: 8     │    │
│  └────────────────────────────────────────────────┘    │
├─────────────────────────────────────────────────────────┤
│  ALERT BANNER (if triggered)                            │
│  ┌────────────────────────────────────────────────┐    │
│  │ !!! CROWD ALERT - HIGH DENSITY !!!            │    │
│  └────────────────────────────────────────────────┘    │
├─────────────────────────────────────────────────────────┤
│  VIDEO FEED WITH OVERLAYS                               │
│  ┌────────────────────────────────────────────────┐    │
│  │                                                 │    │
│  │   🟢─P1─🟢     Heat map overlay (colored)      │    │
│  │     │                                           │    │
│  │   🔴─P2─🔴     Person boxes (colored by       │    │
│  │     │          status: green/orange/red)       │    │
│  │   🔴─P3─🔴                                     │    │
│  │     │          Center points marked            │    │
│  │   🔴─P4─🔴                                     │    │
│  │                                                 │    │
│  │   Person labels (P1, P2, P3...)               │    │
│  │                                                 │    │
│  └────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────┘
```

---

## 🔧 Advanced Configuration

### Adjust Heat Map Settings

Edit `crowd_detector.py`:

```python
# Line ~31-33
self.heat_decay = 0.95          # Heat fade rate (0.9 = faster fade)
self.heat_intensity = 50        # Heat per person (100 = brighter)
```

### Adjust Alert Cooldown

```python
# Line ~30
self.alert_cooldown = 3.0       # Seconds between alerts (5.0 = less frequent)
```

### Adjust Detection Confidence

```python
# Line ~50
results = self.model.predict(frame, device=self.device, verbose=False, conf=0.5)
# conf=0.3 = more detections, conf=0.7 = fewer detections
```

---

## 📸 Saving Screenshots

Press `s` during operation to save a screenshot:
- Filename: `crowd_screenshot_<timestamp>.jpg`
- Includes all overlays and statistics

---

## 🔍 Troubleshooting

### Issue: Not detecting people accurately

**Solutions:**
1. Lower confidence threshold:
   ```python
   conf=0.3  # Line ~50
   ```

2. Better camera angle (side view better than top-down)

3. Improve lighting conditions

### Issue: Too many false alerts

**Solutions:**
1. Increase alert threshold:
   ```bash
   python crowd_detector.py --alert 8  # Instead of 5
   ```

2. Increase alert cooldown in code (line ~30)

### Issue: Heat map is too bright/dim

**Solutions:**
1. Adjust heat intensity (line ~33):
   ```python
   self.heat_intensity = 30  # Lower for dimmer
   self.heat_intensity = 80  # Higher for brighter
   ```

### Issue: Slow performance

**Solutions:**
1. Disable heat map:
   ```bash
   python crowd_detector.py --no-heatmap --source 0 --device cuda
   ```

2. Use smaller YOLO model (edit line ~25):
   ```python
   self.model = YOLO("yolo11s.pt")  # Smaller, faster
   ```

---

## 📊 Multi-Camera Setup

To monitor multiple areas, run multiple instances:

```bash
# Terminal 1 - Entrance
python crowd_detector.py --source "rtsp://camera1/stream" --alert 5 --device cuda

# Terminal 2 - Main floor
python crowd_detector.py --source "rtsp://camera2/stream" --alert 10 --device cuda

# Terminal 3 - Exit
python crowd_detector.py --source "rtsp://camera3/stream" --alert 5 --device cuda
```

---

## 💡 Tips for Best Results

1. **Camera Placement**:
   - Mount at 2-3 meters height
   - 45° downward angle
   - Cover entrance/high-traffic areas

2. **Lighting**:
   - Ensure good lighting
   - Avoid backlighting
   - Use IR cameras for night

3. **Threshold Setting**:
   - Test with normal traffic first
   - Adjust based on venue size
   - Monitor for a day before finalizing

4. **Recording**:
   - Save output for analysis
   - Review peak hours
   - Optimize staffing based on data

---

## 🎯 Integration Ideas

### Add Sound Alert

Edit code around line ~480:

```python
if alert['type'] == 'CRITICAL':
    import winsound
    winsound.Beep(1000, 500)  # Beep sound
```

### Send Email/SMS Alert

```python
if alert['type'] == 'CRITICAL':
    send_email_alert(alert['count'])
    # or
    send_sms_alert(alert['count'])
```

### Log to Database

```python
if alert['type'] == 'CRITICAL':
    db.insert_alert({
        'count': alert['count'],
        'timestamp': alert['timestamp']
    })
```

---

## ✨ Summary

**The crowd detection system provides:**
- ✅ Real-time person counting
- ✅ Heat map visualization
- ✅ Automatic alerts (2+ warning, 5+ critical)
- ✅ Statistics tracking
- ✅ Easy configuration
- ✅ Multi-camera support

**Perfect for retail stores, events, and public spaces!** 🎯

---

## 🚀 Run It Now!

```bash
python crowd_detector.py --source 0 --device cuda --display
```

Press `q` to quit, `s` to screenshot, `r` to reset stats!
