"""
Quick Test Script - YOLO + MediaPipe
=====================================
Simple script to quickly verify both models work on your RTX 2050.

Run: python quick_test.py
"""

import cv2
import numpy as np
import time

print("="*50)
print("YOLO + MediaPipe Quick Test")
print("="*50)

# Test 1: Import YOLO
print("\n[1/4] Testing YOLO import...")
try:
    from ultralytics import YOLO
    print("      ✓ YOLO imported successfully")
except ImportError as e:
    print(f"      ✗ Failed: {e}")
    print("      Run: pip install ultralytics")
    exit(1)

# Test 2: Import MediaPipe
print("\n[2/4] Testing MediaPipe import...")
try:
    import mediapipe as mp
    print("      ✓ MediaPipe imported successfully")
except ImportError as e:
    print(f"      ✗ Failed: {e}")
    print("      Run: pip install mediapipe")
    exit(1)

# Test 3: Load Models
print("\n[3/4] Loading models...")
try:
    yolo_pose = YOLO("yolo11n-pose.pt")
    print("      ✓ YOLO pose model loaded")
except Exception as e:
    print(f"      ✗ YOLO failed: {e}")
    exit(1)

try:
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5
    )
    mp_draw = mp.solutions.drawing_utils
    print("      ✓ MediaPipe Hands model loaded")
except Exception as e:
    print(f"      ✗ MediaPipe failed: {e}")
    exit(1)

# Test 4: Open Camera
print("\n[4/4] Opening camera...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("      ✗ Could not open webcam")
    print("      Try: python quick_test.py with a video file")
    exit(1)
print("      ✓ Camera opened successfully")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("\n" + "="*50)
print("All tests passed! Starting live detection...")
print("Press 'Q' to quit")
print("="*50 + "\n")

# YOLO keypoint indices
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

# FPS counter
fps_time = time.time()
fps_counter = 0
fps = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    height, width = frame.shape[:2]
    
    # FPS calculation
    fps_counter += 1
    if time.time() - fps_time >= 1.0:
        fps = fps_counter
        fps_counter = 0
        fps_time = time.time()
    
    # ========== YOLO Pose Detection ==========
    yolo_results = yolo_pose(frame, verbose=False)
    
    num_people = 0
    wrist_positions = []
    
    for result in yolo_results:
        if result.keypoints is not None:
            keypoints = result.keypoints.xy.cpu().numpy()
            confidences = result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None else None
            
            for person_kpts in keypoints:
                num_people += 1
                
                # Draw all keypoints
                for idx, kpt in enumerate(person_kpts):
                    if kpt[0] > 0 and kpt[1] > 0:
                        x, y = int(kpt[0]), int(kpt[1])
                        
                        # Highlight wrists in red
                        if idx in [9, 10]:  # left_wrist, right_wrist
                            cv2.circle(frame, (x, y), 10, (0, 0, 255), -1)
                            cv2.putText(frame, KEYPOINT_NAMES[idx], (x+12, y),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                            wrist_positions.append((x, y))
                        # Highlight hips in magenta
                        elif idx in [11, 12]:  # left_hip, right_hip
                            cv2.circle(frame, (x, y), 10, (255, 0, 255), -1)
                            cv2.putText(frame, KEYPOINT_NAMES[idx], (x+12, y),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
                        else:
                            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
    
    # ========== MediaPipe Hands Detection ==========
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hand_results = hands.process(rgb_frame)
    
    num_hands = 0
    finger_count = 0
    
    if hand_results.multi_hand_landmarks:
        for hand_landmarks in hand_results.multi_hand_landmarks:
            num_hands += 1
            
            # Draw hand skeleton
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )
            
            # Draw fingertips with labels
            fingertip_indices = [4, 8, 12, 16, 20]
            fingertip_labels = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
            
            for idx, label in zip(fingertip_indices, fingertip_labels):
                lm = hand_landmarks.landmark[idx]
                x, y = int(lm.x * width), int(lm.y * height)
                
                cv2.circle(frame, (x, y), 12, (255, 0, 0), 2)
                cv2.putText(frame, label[0], (x-5, y-15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                finger_count += 1
            
            # Draw wrist
            wrist = hand_landmarks.landmark[0]
            wx, wy = int(wrist.x * width), int(wrist.y * height)
            cv2.circle(frame, (wx, wy), 15, (0, 165, 255), -1)
            cv2.putText(frame, "MP Wrist", (wx+18, wy),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
    
    # ========== Info Overlay ==========
    # Background
    cv2.rectangle(frame, (10, 10), (400, 200), (0, 0, 0), -1)
    cv2.rectangle(frame, (10, 10), (400, 200), (255, 255, 255), 2)
    
    # Title
    cv2.putText(frame, "YOLO + MediaPipe Test", (20, 40),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    
    # Stats
    cv2.putText(frame, f"FPS: {fps}", (20, 70),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    cv2.putText(frame, f"YOLO - People: {num_people}", (20, 100),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(frame, f"YOLO - Wrists found: {len(wrist_positions)}", (20, 125),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    cv2.putText(frame, f"MediaPipe - Hands: {num_hands}", (20, 155),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
    cv2.putText(frame, f"MediaPipe - Fingertips: {finger_count}", (20, 180),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    
    # Legend at bottom
    legend_y = height - 30
    cv2.putText(frame, "RED=YOLO Wrist | ORANGE=MediaPipe Wrist | BLUE=Fingertips | Press Q to quit",
               (10, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    # Display
    cv2.imshow("YOLO + MediaPipe Test", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\nTest completed!")
