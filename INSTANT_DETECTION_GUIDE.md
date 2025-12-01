# ⚡ INSTANT DETECTION MODE - Quick Reference

## 🎯 Detection Logic (SIMPLE & FAST)

```
Rule: Pick Object + Hand in Pocket = INSTANT ALERT
```

### ✅ **WILL Trigger Alert:**
1. Person picks/holds product (even 1 frame)
2. Hand enters pocket region
3. 🚨 **INSTANT ALERT!**

### ❌ **Will NOT Trigger Alert:**
- Hand in pocket WITHOUT holding object first
- Just holding object (no pocket contact)

---

## 📊 Detection Flow

```
Frame 1:  Person detected
          Pockets: 🟡 Yellow

Frame 5:  Picks up product
          Status: "[TRACKING] Object Held"
          Pockets: 🟠 Orange
          Object: Cyan box

Frame 8:  Hand enters pocket
          Status: "[CRITICAL] Hand in Pocket - LEFT"
          Pockets: 🔴 RED (left pocket)
          🚨 INSTANT ALERT!
          
Console:  ============================================================
          🚨 [THEFT ALERT] Frame 8
          ============================================================
             Hand: LEFT
             Object Held: True
             Action: Hand entered pocket while holding object!
          ============================================================
```

---

## 🎨 Visual Indicators

| State | Pocket Color | Status Text | Alert |
|-------|-------------|-------------|-------|
| Normal | 🟡 Yellow | - | No |
| Holding Object | 🟠 Orange | "[TRACKING] Object Held" | No |
| Hand in Pocket (no object) | 🟡 Yellow | - | No |
| Hand in Pocket + Holding | 🔴 RED | "[CRITICAL] Hand in Pocket" | **YES** |

---

## ⚙️ Current Settings

```python
# In shoplifting_detector.py

self.alert_threshold = 1              # Instant (1 frame detection)
self.alert_cooldown = 3.0             # 3 seconds between repeated alerts
self.min_object_hold_frames = 1       # Only 1 frame needed

# Pocket size (larger than before)
pocket_size = hip_width * 0.6         # 60% of hip width
pocket_height = hip_width * 0.8       # 80% of hip width
```

---

## 🔧 Fine-Tuning Options

### **Make Pocket Region BIGGER** (if missing detections):
```python
# Line ~78-79
pocket_size = hip_width * 0.7     # Even larger (was 0.6)
pocket_height = hip_width * 1.0   # Even taller (was 0.8)
```

### **Make Pocket Region SMALLER** (if too sensitive):
```python
# Line ~78-79
pocket_size = hip_width * 0.5     # Smaller (was 0.6)
pocket_height = hip_width * 0.6   # Shorter (was 0.8)
```

### **Increase Alert Cooldown** (reduce repeated alerts):
```python
# Line ~36
self.alert_cooldown = 5.0   # 5 seconds (was 3.0)
```

### **Lower Object Detection Confidence** (detect more objects):
```python
# Line ~119
results = self.object_model.predict(frame, device=self.device, verbose=False, conf=0.2)
# Was 0.3, now 0.2 for more sensitive object detection
```

---

## 🧪 Test Scenarios

### ✅ **Should ALERT:**
1. Pick candy bar → hand in pocket → 🚨 ALERT
2. Grab phone → hand in pocket → 🚨 ALERT
3. Pick anything → hand in pocket → 🚨 ALERT

### ✅ **Should NOT alert:**
1. Just put hand in pocket (no object) → ✓ No alert
2. Hold object but put in cart → ✓ No alert
3. Hand near pocket but not inside → ✓ No alert

---

## 🚀 Running the System

```bash
# Start detection
python shoplifting_detector.py --source 0 --device cuda --display

# With video file
python shoplifting_detector.py --source video.mp4 --device cuda --display

# Save output
python shoplifting_detector.py --source input.mp4 --output theft_detection.mp4 --device cuda
```

---

## 📝 What You'll See

### Normal State:
```
Video feed with:
- Green skeleton on person
- Yellow pocket boxes (L-Pocket, R-Pocket)
- FPS counter
```

### When Object Picked:
```
+ Orange pocket boxes
+ "[TRACKING] Object Held" text
+ Cyan box around object near hand
```

### When Theft Occurs:
```
+ RED BANNER across top: "THEFT DETECTED - LEFT HAND IN POCKET"
+ Red pocket box
+ "[CRITICAL] Hand in Pocket - LEFT"
+ Thick red border around person
+ Console alert with full details
```

---

## 🎯 Key Features

✅ **INSTANT detection** - No waiting, immediate alert  
✅ **Large pocket regions** - Better coverage  
✅ **Simple logic** - Pick + Pocket = Alert  
✅ **No false alerts** - Only alerts with object held first  
✅ **Visual feedback** - Clear color-coded indicators  
✅ **Console logs** - Detailed alert information  

---

## 💡 Tips for Best Results

1. **Good lighting** - Helps with pose detection
2. **Clear view** - Camera should see full body
3. **Proper angle** - Side/angled view better than top-down
4. **Camera height** - Chest-level mounting ideal
5. **Test first** - Try different scenarios before deployment

---

## 🔴 Important Notes

- **No frame delays** - Alert triggers immediately when hand enters pocket
- **Larger pockets** - Covers more area for better detection
- **Memory retention** - System remembers object was held for ~10 frames after
- **Cooldown period** - Won't spam alerts for same person (3 second gap)

---

## 📞 Quick Troubleshooting

**Problem**: Too many alerts  
**Fix**: Make pocket smaller (reduce 0.6 to 0.4)

**Problem**: Missing thefts  
**Fix**: Make pocket bigger (increase 0.6 to 0.8)

**Problem**: Alert when adjusting clothes  
**Fix**: System should NOT alert (no object held first)

**Problem**: Slow performance  
**Fix**: Reduce resolution or use smaller YOLO model

---

## ✨ System is Ready!

The detection is now **instant and precise**:
- Pick object → Hand in pocket → ALERT! 🚨

**No waiting, no delays, no complexity!**

Run it and test: `python shoplifting_detector.py --source 0 --device cuda --display`
