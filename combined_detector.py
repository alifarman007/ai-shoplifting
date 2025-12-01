"""
Combined Detection System
Runs both Shoplifting Detection and Crowd Detection simultaneously
Optimized for RTX 2050 GPU
"""

import cv2
import numpy as np
from ultralytics import YOLO
import argparse
import time
from collections import deque, defaultdict
from datetime import datetime

# Import both detection systems
import sys
import os

class CombinedDetectionSystem:
    def __init__(self, device='cuda', 
                 crowd_alert=5, crowd_warning=2,
                 shoplifting_confidence=0.5):
        """
        Initialize combined detection system
        """
        self.device = device
        
        # Load models
        print("[INFO] Loading YOLOv11 models...")
        self.pose_model = YOLO("yolo11m-pose.pt")  # For shoplifting
        self.object_model = YOLO("yolo11m.pt")     # For both systems
        
        # Crowd detection settings
        self.crowd_alert_threshold = crowd_alert
        self.crowd_warning_threshold = crowd_warning
        self.person_count_history = deque(maxlen=30)
        
        # Shoplifting detection settings
        self.confidence_threshold = shoplifting_confidence
        self.person_states = defaultdict(lambda: {
            'holding_object': False,
            'hand_in_pocket': False,
            'hand_in_pocket_frames': 0,
            'alert_frames': 0,
            'last_alert_time': 0,
            'object_held_time': 0
        })
        
        # Alert cooldowns
        self.shoplifting_cooldown = 3.0
        self.crowd_cooldown = 3.0
        self.last_crowd_alert = 0
        self.last_crowd_warning = 0
        
        # Statistics
        self.total_frames = 0
        self.shoplifting_alerts = 0
        self.crowd_alerts = 0
        self.max_crowd_today = 0
        
        # YOLO keypoints
        self.KEYPOINTS = {
            'nose': 0,
            'left_eye': 1, 'right_eye': 2,
            'left_ear': 3, 'right_ear': 4,
            'left_shoulder': 5, 'right_shoulder': 6,
            'left_elbow': 7, 'right_elbow': 8,
            'left_wrist': 9, 'right_wrist': 10,
            'left_hip': 11, 'right_hip': 12,
            'left_knee': 13, 'right_knee': 14,
            'left_ankle': 15, 'right_ankle': 16
        }
    
    def detect_pocket_region(self, keypoints):
        """Estimate pocket regions based on hip keypoints"""
        pockets = []
        try:
            left_hip = keypoints[self.KEYPOINTS['left_hip']]
            right_hip = keypoints[self.KEYPOINTS['right_hip']]
            
            if left_hip[2] > self.confidence_threshold and right_hip[2] > self.confidence_threshold:
                hip_width = abs(right_hip[0] - left_hip[0])
                pocket_size = hip_width * 0.6
                pocket_height = hip_width * 0.8
                
                left_pocket = (
                    int(left_hip[0] - pocket_size * 0.3),
                    int(left_hip[1]),
                    int(left_hip[0] + pocket_size * 0.7),
                    int(left_hip[1] + pocket_height)
                )
                
                right_pocket = (
                    int(right_hip[0] - pocket_size * 0.7),
                    int(right_hip[1]),
                    int(right_hip[0] + pocket_size * 0.3),
                    int(right_hip[1] + pocket_height)
                )
                
                pockets = [left_pocket, right_pocket]
        except:
            pass
        return pockets
    
    def check_hand_in_pocket(self, keypoints, pockets):
        """Check if hand is in pocket"""
        try:
            left_wrist = keypoints[self.KEYPOINTS['left_wrist']]
            right_wrist = keypoints[self.KEYPOINTS['right_wrist']]
            left_elbow = keypoints[self.KEYPOINTS['left_elbow']]
            right_elbow = keypoints[self.KEYPOINTS['right_elbow']]
            
            hands_data = [
                (left_wrist, left_elbow, 'left'),
                (right_wrist, right_elbow, 'right')
            ]
            
            for wrist, elbow, side in hands_data:
                if wrist[2] < self.confidence_threshold or elbow[2] < self.confidence_threshold:
                    continue
                
                wx, wy = int(wrist[0]), int(wrist[1])
                ex, ey = int(elbow[0]), int(elbow[1])
                
                for pocket_idx, pocket in enumerate(pockets):
                    x1, y1, x2, y2 = pocket
                    wrist_in_pocket = x1 <= wx <= x2 and y1 <= wy <= y2
                    
                    if wrist_in_pocket:
                        hand_angle_ok = ey <= wy + 20
                        if hand_angle_ok:
                            return True, side, pocket_idx
        except:
            pass
        return False, None, None
    
    def detect_held_objects(self, frame, person_box, keypoints):
        """Detect if person is holding an object"""
        try:
            left_wrist = keypoints[self.KEYPOINTS['left_wrist']]
            right_wrist = keypoints[self.KEYPOINTS['right_wrist']]
            
            results = self.object_model.predict(frame, device=self.device, verbose=False, conf=0.3)
            
            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue
                
                for box in boxes:
                    obj_box = box.xyxy[0].cpu().numpy()
                    obj_class = int(box.cls[0])
                    
                    if obj_class == 0:  # Skip person class
                        continue
                    
                    obj_center_x = (obj_box[0] + obj_box[2]) / 2
                    obj_center_y = (obj_box[1] + obj_box[3]) / 2
                    
                    for wrist in [left_wrist, right_wrist]:
                        if wrist[2] < self.confidence_threshold:
                            continue
                        
                        dist = np.sqrt((wrist[0] - obj_center_x)**2 + (wrist[1] - obj_center_y)**2)
                        
                        if dist < 80:
                            return True, obj_box
        except:
            pass
        return False, None
    
    def process_frame(self, frame):
        """Process frame with both detection systems"""
        self.total_frames += 1
        alerts = []
        
        h, w = frame.shape[:2]
        
        # 1. CROWD DETECTION - Count people
        person_results = self.object_model.predict(frame, device=self.device, verbose=False, conf=0.5)
        person_count = 0
        person_boxes_list = []
        
        for result in person_results:
            if result.boxes is None:
                continue
            
            for box in result.boxes:
                if int(box.cls[0]) == 0:  # Person class
                    person_count += 1
                    person_boxes_list.append(box.xyxy[0].cpu().numpy())
        
        # Update crowd statistics
        self.person_count_history.append(person_count)
        self.max_crowd_today = max(self.max_crowd_today, person_count)
        
        # Check crowd alerts
        current_time = time.time()
        crowd_status = "NORMAL"
        crowd_color = (0, 255, 0)
        
        if person_count >= self.crowd_alert_threshold:
            crowd_status = "CRITICAL"
            crowd_color = (0, 0, 255)
            if current_time - self.last_crowd_alert > self.crowd_cooldown:
                self.last_crowd_alert = current_time
                self.crowd_alerts += 1
                alerts.append({
                    'type': 'CROWD_CRITICAL',
                    'count': person_count,
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })
        elif person_count >= self.crowd_warning_threshold:
            crowd_status = "WARNING"
            crowd_color = (0, 165, 255)
            if current_time - self.last_crowd_warning > self.crowd_cooldown:
                self.last_crowd_warning = current_time
                alerts.append({
                    'type': 'CROWD_WARNING',
                    'count': person_count,
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })
        
        # 2. SHOPLIFTING DETECTION - Pose analysis
        pose_results = self.pose_model.predict(frame, device=self.device, verbose=False, conf=0.5)
        
        shoplifting_detected = False
        
        for idx, result in enumerate(pose_results):
            if result.keypoints is None or len(result.keypoints.data) == 0:
                continue
            
            for person_idx, keypoints_data in enumerate(result.keypoints.data):
                keypoints = keypoints_data.cpu().numpy()
                
                person_box = None
                if result.boxes is not None and person_idx < len(result.boxes):
                    person_box = result.boxes[person_idx].xyxy[0].cpu().numpy()
                
                person_id = f"{idx}_{person_idx}"
                
                # Detect pockets
                pockets = self.detect_pocket_region(keypoints)
                
                # Check for held objects
                holding_object, obj_box = self.detect_held_objects(frame, person_box, keypoints)
                
                # Check hand in pocket
                hand_in_pocket, hand_side, pocket_idx = self.check_hand_in_pocket(keypoints, pockets)
                
                # Update state
                state = self.person_states[person_id]
                
                if holding_object:
                    state['holding_object'] = True
                    state['object_held_time'] += 1
                else:
                    state['object_held_time'] = max(0, state['object_held_time'] - 1)
                    if state['object_held_time'] == 0:
                        state['holding_object'] = False
                
                if hand_in_pocket and state['holding_object']:
                    state['hand_in_pocket'] = True
                    state['hand_in_pocket_frames'] += 1
                    state['alert_frames'] = 1  # Instant trigger
                    shoplifting_detected = True
                else:
                    state['hand_in_pocket'] = False
                    state['hand_in_pocket_frames'] = 0
                    state['alert_frames'] = 0
                
                # Draw shoplifting detection
                for pocket in pockets:
                    if hand_in_pocket:
                        color = (0, 0, 255)
                        thickness = 3
                    elif state['holding_object']:
                        color = (0, 165, 255)
                        thickness = 2
                    else:
                        color = (0, 255, 255)
                        thickness = 2
                    cv2.rectangle(frame, (pocket[0], pocket[1]), (pocket[2], pocket[3]), color, thickness)
                
                if holding_object and obj_box is not None:
                    cv2.rectangle(frame, 
                                (int(obj_box[0]), int(obj_box[1])), 
                                (int(obj_box[2]), int(obj_box[3])), 
                                (0, 255, 255), 2)
                
                # Shoplifting alert
                if state['alert_frames'] >= 1 and current_time - state['last_alert_time'] > self.shoplifting_cooldown:
                    state['last_alert_time'] = current_time
                    self.shoplifting_alerts += 1
                    alerts.append({
                        'type': 'SHOPLIFTING',
                        'hand_side': hand_side,
                        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    })
                    
                    if person_box is not None:
                        cv2.rectangle(frame, 
                                    (int(person_box[0]), int(person_box[1])), 
                                    (int(person_box[2]), int(person_box[3])), 
                                    (0, 0, 255), 5)
        
        # 3. Draw crowd boxes
        for person_box in person_boxes_list:
            x1, y1, x2, y2 = map(int, person_box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), crowd_color, 2)
            cv2.circle(frame, ((x1+x2)//2, (y1+y2)//2), 5, crowd_color, -1)
        
        # 4. Create combined status panel
        panel_height = 180
        panel = np.zeros((panel_height, w, 3), dtype=np.uint8)
        panel[:] = (40, 40, 40)
        
        # Crowd status
        cv2.putText(panel, f"CROWD: {crowd_status} ({person_count} people)", 
                   (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, crowd_color, 2)
        
        # Shoplifting status
        theft_status = "THEFT DETECTED!" if shoplifting_detected else "Monitoring"
        theft_color = (0, 0, 255) if shoplifting_detected else (0, 255, 0)
        cv2.putText(panel, f"SHOPLIFTING: {theft_status}", 
                   (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, theft_color, 2)
        
        # Statistics
        cv2.putText(panel, f"Peak: {self.max_crowd_today}  |  Crowd Alerts: {self.crowd_alerts}  |  Theft Alerts: {self.shoplifting_alerts}", 
                   (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        
        # Thresholds
        cv2.putText(panel, f"Thresholds - Crowd: {self.crowd_warning_threshold}/{self.crowd_alert_threshold}  |  Shoplifting: Instant", 
                   (20, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
        
        # Combine
        combined = np.vstack([panel, frame])
        
        # Alert banners
        if shoplifting_detected:
            cv2.rectangle(combined, (0, panel_height), (w, panel_height + 70), (0, 0, 255), -1)
            cv2.putText(combined, "!!! SHOPLIFTING DETECTED !!!", 
                       (w//2 - 250, panel_height + 45), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        
        if crowd_status == "CRITICAL":
            cv2.rectangle(combined, (0, panel_height + 70), (w, panel_height + 130), (0, 0, 255), -1)
            cv2.putText(combined, f"!!! CROWD ALERT: {person_count} PEOPLE !!!", 
                       (w//2 - 250, panel_height + 105), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        return combined, alerts


def main():
    parser = argparse.ArgumentParser(description="Combined Detection System")
    parser.add_argument("--source", type=str, default="0", help="Video source")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--crowd-alert", type=int, default=5, help="Crowd alert threshold")
    parser.add_argument("--crowd-warning", type=int, default=2, help="Crowd warning threshold")
    parser.add_argument("--output", type=str, default=None, help="Output video path")
    parser.add_argument("--display", action="store_true", help="Display window")
    
    args = parser.parse_args()
    
    # Initialize system
    print("[INFO] Initializing Combined Detection System...")
    detector = CombinedDetectionSystem(
        device=args.device,
        crowd_alert=args.crowd_alert,
        crowd_warning=args.crowd_warning
    )
    
    # Open video
    if args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
    else:
        cap = cv2.VideoCapture(args.source)
    
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {args.source}")
        return
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"[INFO] Video: {width}x{height} @ {fps}fps")
    print(f"[INFO] Device: {args.device}")
    print("[INFO] Press 'q' to quit")
    
    out = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(args.output, fourcc, fps, (width, height + 300))
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            processed_frame, alerts = detector.process_frame(frame)
            
            # Print alerts
            for alert in alerts:
                if alert['type'] == 'SHOPLIFTING':
                    print(f"\n{'='*70}")
                    print(f"🚨 [SHOPLIFTING ALERT] {alert['timestamp']}")
                    print(f"{'='*70}")
                    print(f"   Hand: {alert['hand_side'].upper()}")
                    print(f"   Action: Hand in pocket while holding object!")
                    print(f"{'='*70}\n")
                
                elif alert['type'] == 'CROWD_CRITICAL':
                    print(f"\n{'='*70}")
                    print(f"🚨 [CROWD ALERT] {alert['timestamp']}")
                    print(f"{'='*70}")
                    print(f"   People count: {alert['count']}")
                    print(f"   Status: HIGH DENSITY - CRITICAL")
                    print(f"{'='*70}\n")
                
                elif alert['type'] == 'CROWD_WARNING':
                    print(f"\n{'='*70}")
                    print(f"⚠️  [CROWD WARNING] {alert['timestamp']}")
                    print(f"{'='*70}")
                    print(f"   People count: {alert['count']}")
                    print(f"   Status: Crowd growing")
                    print(f"{'='*70}\n")
            
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                current_fps = frame_count / elapsed
                print(f"[INFO] Frame {frame_count} | FPS: {current_fps:.1f}")
            
            if out is not None:
                out.write(processed_frame)
            
            if args.display or args.source == "0":
                cv2.imshow("Combined Detection System", processed_frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    
    finally:
        cap.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()
        
        total_time = time.time() - start_time
        print(f"\n{'='*70}")
        print("FINAL STATISTICS")
        print(f"{'='*70}")
        print(f"Total frames: {frame_count}")
        print(f"Processing time: {total_time:.2f}s")
        print(f"Average FPS: {frame_count/total_time:.2f}")
        print(f"Peak crowd: {detector.max_crowd_today}")
        print(f"Crowd alerts: {detector.crowd_alerts}")
        print(f"Shoplifting alerts: {detector.shoplifting_alerts}")
        print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
