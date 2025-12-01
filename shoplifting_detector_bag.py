"""
Bag Shoplifting Detection System
Detects when someone puts an item into a bag (purse, backpack, shopping bag, etc.)
Optimized for RTX 2050 GPU
"""

import cv2
import numpy as np
from ultralytics import YOLO
import argparse
from collections import defaultdict
import time
from datetime import datetime

class BagShopliftingDetector:
    def __init__(self, device='cuda', confidence_threshold=0.5):
        """
        Initialize bag shoplifting detection system
        
        Args:
            device: 'cuda' or 'cpu'
            confidence_threshold: Minimum confidence for detection
        """
        self.device = device
        self.confidence_threshold = confidence_threshold
        
        # Load YOLO models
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
        
        # Bag classes in COCO dataset
        self.BAG_CLASSES = {
            24: 'backpack',
            26: 'handbag',
            28: 'suitcase'
        }
        
        # Tracking data
        self.person_states = defaultdict(lambda: {
            'holding_object': False,
            'has_bag': False,
            'bag_boxes': [],
            'held_object_box': None,
            'object_held_time': 0,
            'hand_near_bag': False,
            'hand_near_bag_frames': 0,
            'last_alert_time': 0
        })
        
        # Alert parameters
        self.alert_threshold = 1  # Instant alert
        self.alert_cooldown = 3.0  # Seconds between alerts
        
        # Statistics
        self.total_alerts = 0
        self.total_frames = 0
        
    def detect_bags(self, frame):
        """
        Detect all bags in the frame
        Returns: list of bag detections with boxes and classes
        """
        bags = []
        
        results = self.object_model.predict(frame, device=self.device, verbose=False, conf=0.4)
        
        for result in results:
            if result.boxes is None:
                continue
            
            boxes = result.boxes
            for box in boxes:
                class_id = int(box.cls[0])
                
                # Check if it's a bag class
                if class_id in self.BAG_CLASSES:
                    bbox = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    
                    bags.append({
                        'bbox': bbox,
                        'class_id': class_id,
                        'class_name': self.BAG_CLASSES[class_id],
                        'confidence': conf
                    })
        
        return bags
    
    def detect_held_objects(self, frame, keypoints, person_box):
        """
        Detect objects being held by person (excluding bags and person class)
        """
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
                    obj_conf = float(box.conf[0])
                    
                    # Skip person class and bag classes
                    if obj_class == 0 or obj_class in self.BAG_CLASSES:
                        continue
                    
                    # Get object center
                    obj_center_x = (obj_box[0] + obj_box[2]) / 2
                    obj_center_y = (obj_box[1] + obj_box[3]) / 2
                    
                    # Check if object is near hands
                    for wrist in [left_wrist, right_wrist]:
                        if wrist[2] < self.confidence_threshold:
                            continue
                        
                        dist = np.sqrt((wrist[0] - obj_center_x)**2 + (wrist[1] - obj_center_y)**2)
                        
                        # If object is within 80 pixels of hand
                        if dist < 80:
                            return True, obj_box, obj_class
        except:
            pass
        
        return False, None, None
    
    def check_hand_near_bag(self, keypoints, bags):
        """
        Check if hand is near or inside any bag
        Returns: (is_near, hand_side, bag_index, bag_info)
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
                # Skip if keypoints not detected
                if wrist[2] < self.confidence_threshold or elbow[2] < self.confidence_threshold:
                    continue
                
                wx, wy = int(wrist[0]), int(wrist[1])
                
                # Check each bag
                for bag_idx, bag in enumerate(bags):
                    bbox = bag['bbox']
                    x1, y1, x2, y2 = map(int, bbox)
                    
                    # Expand bag region slightly for "near" detection
                    margin = 30  # pixels
                    x1_expanded = x1 - margin
                    y1_expanded = y1 - margin
                    x2_expanded = x2 + margin
                    y2_expanded = y2 + margin
                    
                    # Check if wrist is near or inside bag
                    if x1_expanded <= wx <= x2_expanded and y1_expanded <= wy <= y2_expanded:
                        return True, side, bag_idx, bag
        except:
            pass
        
        return False, None, None, None
    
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
        Process a single frame and detect bag shoplifting
        """
        self.total_frames += 1
        alerts = []
        
        h, w = frame.shape[:2]
        
        # 1. Detect all bags in frame
        all_bags = self.detect_bags(frame)
        
        # 2. Run pose detection
        pose_results = self.pose_model.predict(frame, device=self.device, verbose=False, conf=0.5)
        
        for idx, result in enumerate(pose_results):
            if result.keypoints is None or len(result.keypoints.data) == 0:
                continue
            
            # Process each detected person
            for person_idx, keypoints_data in enumerate(result.keypoints.data):
                keypoints = keypoints_data.cpu().numpy()
                
                # Get person bounding box
                person_box = None
                if result.boxes is not None and person_idx < len(result.boxes):
                    person_box = result.boxes[person_idx].xyxy[0].cpu().numpy()
                
                # Create unique person ID
                person_id = f"{idx}_{person_idx}"
                
                # Get person state
                state = self.person_states[person_id]
                
                # 3. Find bags near this person
                person_bags = []
                if person_box is not None:
                    px1, py1, px2, py2 = person_box
                    person_center_x = (px1 + px2) / 2
                    person_center_y = (py1 + py2) / 2
                    
                    for bag in all_bags:
                        bx1, by1, bx2, by2 = bag['bbox']
                        bag_center_x = (bx1 + bx2) / 2
                        bag_center_y = (by1 + by2) / 2
                        
                        # Check if bag is near person (within reasonable distance)
                        dist = np.sqrt((person_center_x - bag_center_x)**2 + 
                                     (person_center_y - bag_center_y)**2)
                        
                        if dist < 200:  # Bag within 200 pixels of person
                            person_bags.append(bag)
                
                state['has_bag'] = len(person_bags) > 0
                state['bag_boxes'] = person_bags
                
                # 4. Check if holding object
                holding_object, obj_box, obj_class = self.detect_held_objects(frame, keypoints, person_box)
                
                if holding_object:
                    state['holding_object'] = True
                    state['held_object_box'] = obj_box
                    state['object_held_time'] += 1
                else:
                    state['object_held_time'] = max(0, state['object_held_time'] - 1)
                    if state['object_held_time'] == 0:
                        state['holding_object'] = False
                        state['held_object_box'] = None
                
                # 5. Check if hand is near/in bag
                hand_near_bag = False
                hand_side = None
                bag_info = None
                
                if state['has_bag']:
                    hand_near_bag, hand_side, bag_idx, bag_info = self.check_hand_near_bag(
                        keypoints, person_bags
                    )
                
                state['hand_near_bag'] = hand_near_bag
                
                # 6. ALERT LOGIC: Object held + hand near bag = THEFT
                current_time = time.time()
                theft_detected = False
                
                if hand_near_bag and state['holding_object']:
                    state['hand_near_bag_frames'] += 1
                    theft_detected = True
                    
                    # Trigger alert
                    if current_time - state['last_alert_time'] > self.alert_cooldown:
                        state['last_alert_time'] = current_time
                        self.total_alerts += 1
                        
                        alerts.append({
                            'person_id': person_id,
                            'hand_side': hand_side,
                            'bag_type': bag_info['class_name'] if bag_info else 'bag',
                            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            'frames_detected': state['hand_near_bag_frames']
                        })
                else:
                    state['hand_near_bag_frames'] = 0
                
                # 7. VISUALIZATION
                
                # Draw skeleton
                self.draw_skeleton(frame, keypoints)
                
                # Draw person box with status color
                if person_box is not None:
                    px1, py1, px2, py2 = map(int, person_box)
                    
                    if theft_detected:
                        box_color = (0, 0, 255)  # Red
                        thickness = 5
                    elif state['holding_object']:
                        box_color = (0, 165, 255)  # Orange
                        thickness = 3
                    elif state['has_bag']:
                        box_color = (0, 255, 255)  # Yellow
                        thickness = 2
                    else:
                        box_color = (0, 255, 0)  # Green
                        thickness = 2
                    
                    cv2.rectangle(frame, (px1, py1), (px2, py2), box_color, thickness)
                
                # Draw bags near this person
                for bag in person_bags:
                    bx1, by1, bx2, by2 = map(int, bag['bbox'])
                    
                    if hand_near_bag:
                        bag_color = (0, 0, 255)  # Red - hand near/in bag
                        bag_thickness = 4
                    elif state['holding_object']:
                        bag_color = (0, 165, 255)  # Orange - holding object
                        bag_thickness = 3
                    else:
                        bag_color = (255, 255, 0)  # Cyan - bag detected
                        bag_thickness = 2
                    
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), bag_color, bag_thickness)
                    
                    # Label bag
                    label = f"{bag['class_name']} {bag['confidence']:.2f}"
                    cv2.putText(frame, label, (bx1, by1 - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, bag_color, 2)
                
                # Draw held object
                if state['held_object_box'] is not None:
                    ox1, oy1, ox2, oy2 = map(int, state['held_object_box'])
                    cv2.rectangle(frame, (ox1, oy1), (ox2, oy2), (0, 255, 255), 2)
                    cv2.putText(frame, "HOLDING ITEM!", (ox1, oy1 - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                # Status indicators
                status_y = 80
                
                if state['has_bag']:
                    cv2.putText(frame, f"[DETECTED] Bag present - {len(person_bags)} bag(s)", 
                              (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 
                              0.7, (255, 255, 0), 2)
                    status_y += 30
                
                if state['holding_object']:
                    cv2.putText(frame, f"[TRACKING] Holding object", 
                              (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 
                              0.7, (0, 255, 255), 2)
                    status_y += 30
                
                if hand_near_bag:
                    cv2.putText(frame, f"[CRITICAL] Hand in bag - {hand_side.upper()}", 
                              (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 
                              0.7, (0, 0, 255), 2)
                    status_y += 30
                
                # Draw THEFT alert banner
                if theft_detected:
                    if person_box is not None:
                        cv2.rectangle(frame, 
                                    (int(person_box[0]), int(person_box[1])), 
                                    (int(person_box[2]), int(person_box[3])), 
                                    (0, 0, 255), 5)
                    
                    # Alert banner
                    bag_type = bag_info['class_name'] if bag_info else 'BAG'
                    alert_text = f"!!! THEFT DETECTED - ITEM PUT IN {bag_type.upper()} !!!"
                    cv2.rectangle(frame, (0, 0), (w, 70), (0, 0, 255), -1)
                    cv2.putText(frame, alert_text, 
                              (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 
                              1.0, (255, 255, 255), 3)
        
        return frame, alerts


def main():
    parser = argparse.ArgumentParser(description="Bag Shoplifting Detection System")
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
    print("[INFO] Initializing Bag Shoplifting Detector...")
    detector = BagShopliftingDetector(device=args.device)
    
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
    print("[INFO] Detecting: backpacks, handbags, suitcases")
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
                print(f"\n{'='*70}")
                print(f"🚨 [BAG THEFT ALERT] {alert['timestamp']}")
                print(f"{'='*70}")
                print(f"   Hand: {alert['hand_side'].upper()}")
                print(f"   Bag Type: {alert['bag_type'].upper()}")
                print(f"   Action: Item put into bag while holding object!")
                print(f"   Detection frames: {alert['frames_detected']}")
                print(f"{'='*70}\n")
            
            # Calculate and display FPS
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                current_fps = frame_count / elapsed
                print(f"[INFO] Frame {frame_count} | FPS: {current_fps:.1f} | "
                      f"Total Alerts: {detector.total_alerts}")
            
            # Save frame if output specified
            if out is not None:
                out.write(processed_frame)
            
            # Display frame
            if args.display or args.source == "0":
                cv2.imshow("Bag Shoplifting Detection", processed_frame)
                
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
        print(f"\n{'='*70}")
        print("FINAL STATISTICS")
        print(f"{'='*70}")
        print(f"Total frames processed: {frame_count}")
        print(f"Processing time: {total_time:.2f}s")
        print(f"Average FPS: {frame_count/total_time:.2f}")
        print(f"Total bag theft alerts: {detector.total_alerts}")
        print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
