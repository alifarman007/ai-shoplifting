"""
Shoplifting Detection System
Detects hand-in-pocket behavior using YOLOv11-pose
Optimized for RTX 2050 GPU
"""

import cv2
import numpy as np
from ultralytics import YOLO
import argparse
from collections import deque, defaultdict
import time

class ShopliftingDetector:
    def __init__(self, device='cuda', confidence_threshold=0.5):
        """
        Initialize the shoplifting detection system
        
        Args:
            device: 'cuda' or 'cpu'
            confidence_threshold: Minimum confidence for pose detection
        """
        self.device = device
        self.confidence_threshold = confidence_threshold
        
        # Load YOLOv11 models
        print("[INFO] Loading YOLOv11 models...")
        self.pose_model = YOLO("yolo11m-pose.pt")  # For pose detection
        self.object_model = YOLO("yolo11m.pt")     # For object detection
        
        # YOLO-pose keypoint indices (COCO format)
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
        
        # Tracking data
        self.person_states = defaultdict(lambda: {
            'holding_object': False,
            'hand_in_pocket': False,
            'hand_in_pocket_frames': 0,
            'alert_frames': 0,
            'last_alert_time': 0,
            'object_held_time': 0
        })
        
        # Alert parameters
        self.alert_threshold = 1  # INSTANT alert when hand enters pocket (was 10)
        self.alert_cooldown = 3.0  # Seconds between alerts for same person
        self.min_object_hold_frames = 1  # Only 1 frame holding object needed (was 5)
        
    def detect_pocket_region(self, keypoints):
        """
        Estimate pocket regions based on hip keypoints
        Returns: [(x1, y1, x2, y2), ...] for left and right pockets
        """
        pockets = []
        
        try:
            left_hip = keypoints[self.KEYPOINTS['left_hip']]
            right_hip = keypoints[self.KEYPOINTS['right_hip']]
            
            # Only process if keypoints are detected with confidence
            if left_hip[2] > self.confidence_threshold and right_hip[2] > self.confidence_threshold:
                hip_width = abs(right_hip[0] - left_hip[0])
                hip_height = abs(right_hip[1] - left_hip[1])
                
                # Define pocket regions (below hips, slightly to the side)
                # LARGER POCKET SIZE for better detection
                pocket_size = hip_width * 1.1  # Increased from 0.4
                pocket_height = hip_width * 0.9  # Increased from 0.6
                
                # OFFSET to start pocket region above hip point
                vertical_offset = hip_width * 0.3  # Adjust this value (0.2-0.5 works well)
            
                # Left pocket
                left_pocket = (
                    int(left_hip[0] - pocket_size * 0.3),
                    int(left_hip[1] - vertical_offset),
                    int(left_hip[0] + pocket_size * 0.7),
                    int(left_hip[1] + pocket_height)
                )
                
                # Right pocket
                right_pocket = (
                    int(right_hip[0] - pocket_size * 0.7),
                    int(right_hip[1] - vertical_offset),
                    int(right_hip[0] + pocket_size * 0.3),
                    int(right_hip[1] + pocket_height)
                )
                
                pockets = [left_pocket, right_pocket]
        except Exception as e:
            pass
        
        return pockets
    
    def check_hand_in_pocket(self, keypoints, pockets):
        """
        Check if either hand/fingers are actually inside a pocket region
        More precise detection using wrist + elbow angle
        """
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
                # Skip if keypoints not detected with confidence
                if wrist[2] < self.confidence_threshold or elbow[2] < self.confidence_threshold:
                    continue
                
                wx, wy = int(wrist[0]), int(wrist[1])
                ex, ey = int(elbow[0]), int(elbow[1])
                
                # Check each pocket
                for pocket_idx, pocket in enumerate(pockets):
                    x1, y1, x2, y2 = pocket
                    
                    # Check if wrist is inside pocket
                    wrist_in_pocket = x1 <= wx <= x2 and y1 <= wy <= y2
                    
                    if wrist_in_pocket:
                        # Additional check: hand should be moving downward/inward
                        # Elbow should be above or at similar level to wrist
                        hand_angle_ok = ey <= wy + 20  # Elbow not too far below wrist
                        
                        if hand_angle_ok:
                            return True, side, pocket_idx
        except:
            pass
        
        return False, None, None
    
    def detect_held_objects(self, frame, person_box, keypoints):
        """
        Detect if person is holding an object near their hands
        """
        try:
            # Get wrist positions
            left_wrist = keypoints[self.KEYPOINTS['left_wrist']]
            right_wrist = keypoints[self.KEYPOINTS['right_wrist']]
            
            # Run object detection
            results = self.object_model.predict(frame, device=self.device, verbose=False, conf=0.3)
            
            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue
                
                for box in boxes:
                    # Get object info
                    obj_box = box.xyxy[0].cpu().numpy()
                    obj_class = int(box.cls[0])
                    obj_conf = float(box.conf[0])
                    
                    # Skip person class
                    if obj_class == 0:  # Person class in COCO
                        continue
                    
                    # Check if object is near hands
                    obj_center_x = (obj_box[0] + obj_box[2]) / 2
                    obj_center_y = (obj_box[1] + obj_box[3]) / 2
                    
                    for wrist in [left_wrist, right_wrist]:
                        if wrist[2] < self.confidence_threshold:
                            continue
                        
                        dist = np.sqrt((wrist[0] - obj_center_x)**2 + (wrist[1] - obj_center_y)**2)
                        
                        # If object is within 80 pixels of hand
                        if dist < 80:
                            return True, obj_box
            
        except Exception as e:
            pass
        
        return False, None
    
    def draw_skeleton(self, frame, keypoints):
        """
        Draw pose skeleton on frame
        """
        # Define skeleton connections
        skeleton = [
            (5, 7), (7, 9),    # Left arm
            (6, 8), (8, 10),   # Right arm
            (5, 6),            # Shoulders
            (5, 11), (6, 12),  # Torso
            (11, 12),          # Hips
            (11, 13), (13, 15), # Left leg
            (12, 14), (14, 16)  # Right leg
        ]
        
        # Draw keypoints
        for i, kpt in enumerate(keypoints):
            if kpt[2] > self.confidence_threshold:
                cv2.circle(frame, (int(kpt[0]), int(kpt[1])), 4, (0, 255, 0), -1)
        
        # Draw skeleton lines
        for start_idx, end_idx in skeleton:
            if (keypoints[start_idx][2] > self.confidence_threshold and 
                keypoints[end_idx][2] > self.confidence_threshold):
                start_point = (int(keypoints[start_idx][0]), int(keypoints[start_idx][1]))
                end_point = (int(keypoints[end_idx][0]), int(keypoints[end_idx][1]))
                cv2.line(frame, start_point, end_point, (255, 200, 0), 2)
    
    def process_frame(self, frame):
        """
        Process a single frame and detect suspicious behavior
        """
        alerts = []
        
        # Run pose detection
        pose_results = self.pose_model.predict(frame, device=self.device, verbose=False, conf=0.5)
        
        for idx, result in enumerate(pose_results):
            if result.keypoints is None or len(result.keypoints.data) == 0:
                continue
            
            # Process each detected person
            for person_idx, keypoints_data in enumerate(result.keypoints.data):
                keypoints = keypoints_data.cpu().numpy()
                
                # Get person bounding box if available
                person_box = None
                if result.boxes is not None and person_idx < len(result.boxes):
                    person_box = result.boxes[person_idx].xyxy[0].cpu().numpy()
                
                # Create unique person ID (simplified - in production use tracking)
                person_id = f"{idx}_{person_idx}"
                
                # Detect pocket regions
                pockets = self.detect_pocket_region(keypoints)
                
                # Check if holding object
                holding_object, obj_box = self.detect_held_objects(frame, person_box, keypoints)
                
                # Check if hand is in pocket
                hand_in_pocket, hand_side, pocket_idx = self.check_hand_in_pocket(keypoints, pockets)
                
                # Update person state
                state = self.person_states[person_id]
                
                # SIMPLIFIED STATE MACHINE - INSTANT DETECTION
                # Step 1: Track if object is being held (even 1 frame is enough)
                if holding_object:
                    state['holding_object'] = True
                    state['object_held_time'] += 1
                else:
                    # Reset after 10 frames of not holding
                    state['object_held_time'] = max(0, state['object_held_time'] - 1)
                    if state['object_held_time'] == 0:
                        state['holding_object'] = False
                
                # Step 2: INSTANT ALERT if hand in pocket AND object was held
                if hand_in_pocket and state['holding_object']:
                    state['hand_in_pocket'] = True
                    state['hand_in_pocket_frames'] += 1
                    state['alert_frames'] = self.alert_threshold  # Instant trigger
                else:
                    state['hand_in_pocket'] = False
                    state['hand_in_pocket_frames'] = 0
                    state['alert_frames'] = 0
                
                # Draw visualization
                self.draw_skeleton(frame, keypoints)
                
                # Draw pocket regions with different colors
                for idx, pocket in enumerate(pockets):
                    if hand_in_pocket and idx == pocket_idx:
                        # Red when hand is inside
                        color = (0, 0, 255)
                        thickness = 3
                    elif state['holding_object']:
                        # Orange when holding object
                        color = (0, 165, 255)
                        thickness = 2
                    else:
                        # Yellow normally
                        color = (0, 255, 255)
                        thickness = 2
                    
                    cv2.rectangle(frame, (pocket[0], pocket[1]), (pocket[2], pocket[3]), color, thickness)
                    
                    # Add pocket label
                    if idx == 0:
                        label = "L-Pocket"
                    else:
                        label = "R-Pocket"
                    cv2.putText(frame, label, (pocket[0], pocket[1] - 5),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # Draw object box if holding
                if holding_object and obj_box is not None:
                    cv2.rectangle(frame, 
                                (int(obj_box[0]), int(obj_box[1])), 
                                (int(obj_box[2]), int(obj_box[3])), 
                                (0, 255, 255), 2)
                    cv2.putText(frame, "HOLDING OBJECT!", 
                              (int(obj_box[0]), int(obj_box[1]) - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                # Show status indicators
                status_y = 80
                if state['holding_object']:
                    cv2.putText(frame, f"[TRACKING] Object Held", 
                              (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 
                              0.7, (0, 255, 255), 2)
                    status_y += 30
                
                if state['hand_in_pocket'] and state['holding_object']:
                    cv2.putText(frame, f"[CRITICAL] Hand in Pocket - {hand_side.upper()}", 
                              (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 
                              0.7, (0, 0, 255), 2)
                    status_y += 30
                
                # Trigger alert IMMEDIATELY if hand in pocket while holding object
                current_time = time.time()
                if (state['alert_frames'] >= self.alert_threshold and 
                    current_time - state['last_alert_time'] > self.alert_cooldown):
                    
                    state['last_alert_time'] = current_time
                    alerts.append({
                        'person_id': person_id,
                        'keypoints': keypoints,
                        'holding_object': holding_object,
                        'hand_side': hand_side,
                        'frames_detected': state['alert_frames']
                    })
                    
                    # Draw alert box
                    if person_box is not None:
                        cv2.rectangle(frame, 
                                    (int(person_box[0]), int(person_box[1])), 
                                    (int(person_box[2]), int(person_box[3])), 
                                    (0, 0, 255), 5)
                    
                    # Draw prominent alert
                    alert_text = f"!!! THEFT DETECTED - {hand_side.upper()} HAND IN POCKET !!!"
                    cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), (0, 0, 255), -1)
                    cv2.putText(frame, alert_text, 
                              (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 
                              1.0, (255, 255, 255), 3)
        
        return frame, alerts


def main():
    parser = argparse.ArgumentParser(description="Shoplifting Detection System")
    parser.add_argument("--source", type=str, default="0", 
                       help="Video source: 0 for webcam, or path to video file")
    parser.add_argument("--device", type=str, default="cuda", 
                       help="Device to run inference: 'cuda' or 'cpu'")
    parser.add_argument("--output", type=str, default=None, 
                       help="Path to save output video (optional)")
    parser.add_argument("--display", action="store_true", 
                       help="Display video window")
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = ShopliftingDetector(device=args.device)
    
    # Open video source
    if args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
    else:
        cap = cv2.VideoCapture(args.source)
    
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {args.source}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"[INFO] Video: {width}x{height} @ {fps}fps")
    print(f"[INFO] Device: {args.device}")
    print("[INFO] Press 'q' to quit")
    
    # Setup video writer if output specified
    out = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process frame
            processed_frame, alerts = detector.process_frame(frame)
            
            # Print alerts
            for alert in alerts:
                print(f"\n{'='*60}")
                print(f"🚨 [THEFT ALERT] Frame {frame_count}")
                print(f"{'='*60}")
                print(f"   Hand: {alert['hand_side'].upper()}")
                print(f"   Object Held: {alert['holding_object']}")
                print(f"   Action: Hand entered pocket while holding object!")
                print(f"{'='*60}\n")
            
            # Calculate FPS
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                current_fps = frame_count / elapsed
                cv2.putText(processed_frame, f"FPS: {current_fps:.1f}", 
                          (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                          0.7, (0, 255, 0), 2)
            
            # Save frame if output specified
            if out is not None:
                out.write(processed_frame)
            
            # Display frame
            if args.display or args.source == "0":
                cv2.imshow("Shoplifting Detection", processed_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
    
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    
    finally:
        # Cleanup
        cap.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()
        
        total_time = time.time() - start_time
        print(f"\n[INFO] Processed {frame_count} frames in {total_time:.2f}s")
        print(f"[INFO] Average FPS: {frame_count/total_time:.2f}")


if __name__ == "__main__":
    main()
