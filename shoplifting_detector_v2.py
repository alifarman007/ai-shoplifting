"""
Shoplifting Detection System v2
- Tracks each person with unique ID
- Detects which specific person is holding an object
- Only alerts when THAT person puts hand in pocket
- Shows person ID in alerts
Optimized for RTX 2050 GPU and 4K RTSP streams
"""

import cv2
import numpy as np
from ultralytics import YOLO
import argparse
from collections import deque, defaultdict
import time
import threading


class RTSPVideoCapture:
    """
    Threaded RTSP capture to prevent frame buffering lag.
    """
    def __init__(self, source, buffer_size=2):
        self.source = source
        self.cap = None
        self.frame = None
        self.ret = False
        self.running = False
        self.lock = threading.Lock()
        self.buffer_size = buffer_size
        self.fps = 30
        self.width = 1920
        self.height = 1080
        
    def start(self):
        if isinstance(self.source, str) and self.source.startswith('rtsp'):
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)
        else:
            self.cap = cv2.VideoCapture(self.source)
        
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video source: {self.source}")
        
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 30
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()
        time.sleep(0.5)
        return self
    
    def _reader(self):
        while self.running:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret = ret
                self.frame = frame
            if not ret:
                time.sleep(0.01)
    
    def read(self):
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else None
    
    def release(self):
        self.running = False
        if hasattr(self, 'thread') and self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()
    
    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        elif prop == cv2.CAP_PROP_FRAME_WIDTH:
            return self.width
        elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return self.height
        return self.cap.get(prop) if self.cap else 0
    
    def isOpened(self):
        return self.cap is not None and self.cap.isOpened()


class PersonTracker:
    """
    Simple IOU-based person tracker.
    Assigns consistent IDs to persons across frames.
    """
    def __init__(self, iou_threshold=0.3, max_lost_frames=30):
        self.iou_threshold = iou_threshold
        self.max_lost_frames = max_lost_frames
        self.tracks = {}  # track_id -> {'box': box, 'lost_frames': 0}
        self.next_id = 1
    
    def _calculate_iou(self, box1, box2):
        """Calculate Intersection over Union"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def update(self, boxes):
        """
        Update tracks with new detections.
        Returns: dict mapping detection index to track_id
        """
        # Increment lost frames for all tracks
        for track_id in list(self.tracks.keys()):
            self.tracks[track_id]['lost_frames'] += 1
            # Remove old tracks
            if self.tracks[track_id]['lost_frames'] > self.max_lost_frames:
                del self.tracks[track_id]
        
        detection_to_track = {}
        
        if not boxes:
            return detection_to_track
        
        # Match detections to existing tracks using IOU
        used_tracks = set()
        used_detections = set()
        
        # Calculate all IOUs
        matches = []
        for det_idx, det_box in enumerate(boxes):
            for track_id, track_data in self.tracks.items():
                iou = self._calculate_iou(det_box, track_data['box'])
                if iou >= self.iou_threshold:
                    matches.append((iou, det_idx, track_id))
        
        # Sort by IOU descending and greedily assign
        matches.sort(reverse=True)
        for iou, det_idx, track_id in matches:
            if det_idx in used_detections or track_id in used_tracks:
                continue
            
            # Update track
            self.tracks[track_id]['box'] = boxes[det_idx]
            self.tracks[track_id]['lost_frames'] = 0
            detection_to_track[det_idx] = track_id
            used_tracks.add(track_id)
            used_detections.add(det_idx)
        
        # Create new tracks for unmatched detections
        for det_idx, det_box in enumerate(boxes):
            if det_idx not in used_detections:
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = {
                    'box': det_box,
                    'lost_frames': 0
                }
                detection_to_track[det_idx] = track_id
        
        return detection_to_track


class ShopliftingDetector:
    def __init__(self, device='cuda', confidence_threshold=0.5,
                 process_width=960, process_height=540,
                 skip_object_detection_frames=2):
        """
        Initialize the shoplifting detection system
        """
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.process_width = process_width
        self.process_height = process_height
        self.skip_object_detection_frames = skip_object_detection_frames
        
        # Load YOLOv11 models
        print("[INFO] Loading YOLOv11 models...")
        self.pose_model = YOLO("yolo11m-pose.pt")
        self.object_model = YOLO("yolo11m.pt")
        
        # Warm up models
        print("[INFO] Warming up models...")
        dummy = np.zeros((self.process_height, self.process_width, 3), dtype=np.uint8)
        self.pose_model.predict(dummy, device=self.device, verbose=False)
        self.object_model.predict(dummy, device=self.device, verbose=False)
        print("[INFO] Models ready!")
        
        # Person tracker
        self.tracker = PersonTracker(iou_threshold=0.3, max_lost_frames=30)
        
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
        
        # Per-person state tracking (by track_id)
        self.person_states = defaultdict(lambda: {
            'holding_object': False,
            'held_object_name': None,
            'held_object_box': None,
            'hand_in_pocket': False,
            'hand_in_pocket_frames': 0,
            'object_held_frames': 0,
            'last_alert_time': 0,
            'color': None  # Unique color for this person
        })
        
        # Alert parameters
        self.alert_threshold = 1  # Instant alert
        self.alert_cooldown = 3.0
        self.object_memory_frames = 60  # Remember object for 60 frames after release
        
        # Frame counter
        self.frame_counter = 0
        
        # Cached objects
        self.cached_objects = []
        self.cached_objects_frame = 0
        
        # FPS tracking
        self.fps_history = deque(maxlen=30)
        self.last_time = time.time()
        
        # COCO class names for common retail items
        self.COCO_CLASSES = {
            0: 'person', 24: 'backpack', 25: 'umbrella', 26: 'handbag', 27: 'tie',
            28: 'suitcase', 39: 'bottle', 40: 'wine glass', 41: 'cup', 42: 'fork',
            43: 'knife', 44: 'spoon', 45: 'bowl', 46: 'banana', 47: 'apple',
            48: 'sandwich', 49: 'orange', 50: 'broccoli', 51: 'carrot', 52: 'hot dog',
            53: 'pizza', 54: 'donut', 55: 'cake', 56: 'chair', 63: 'laptop',
            64: 'mouse', 65: 'remote', 66: 'keyboard', 67: 'cell phone', 73: 'book',
            74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier',
            79: 'toothbrush'
        }
        
        # Generate unique colors for person IDs
        np.random.seed(42)
        self.id_colors = {}
    
    def _get_person_color(self, track_id):
        """Get a consistent color for a person ID"""
        if track_id not in self.id_colors:
            # Generate a bright, visible color
            hue = (track_id * 37) % 180  # Spread hues
            color_hsv = np.uint8([[[hue, 255, 255]]])
            color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0][0]
            self.id_colors[track_id] = tuple(map(int, color_bgr))
        return self.id_colors[track_id]
    
    def detect_pocket_region(self, keypoints):
        """Estimate pocket regions based on hip keypoints"""
        pockets = []
        
        try:
            left_hip = keypoints[self.KEYPOINTS['left_hip']]
            right_hip = keypoints[self.KEYPOINTS['right_hip']]
            
            if left_hip[2] > self.confidence_threshold and right_hip[2] > self.confidence_threshold:
                hip_width = abs(right_hip[0] - left_hip[0])
                
                pocket_size = hip_width * 1.1
                pocket_height = hip_width * 0.9
                vertical_offset = hip_width * 0.3
            
                left_pocket = (
                    int(left_hip[0] - pocket_size * 0.3),
                    int(left_hip[1] - vertical_offset),
                    int(left_hip[0] + pocket_size * 0.7),
                    int(left_hip[1] + pocket_height)
                )
                
                right_pocket = (
                    int(right_hip[0] - pocket_size * 0.7),
                    int(right_hip[1] - vertical_offset),
                    int(right_hip[0] + pocket_size * 0.3),
                    int(right_hip[1] + pocket_height)
                )
                
                pockets = [left_pocket, right_pocket]
        except Exception:
            pass
        
        return pockets
    
    def check_hand_in_pocket(self, keypoints, pockets):
        """Check if hand is in pocket region"""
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
        except Exception:
            pass
        
        return False, None, None
    
    def detect_objects(self, frame):
        """Detect all objects in frame (cached)"""
        should_detect = (self.frame_counter % (self.skip_object_detection_frames + 1) == 0)
        
        if should_detect or not self.cached_objects:
            try:
                results = self.object_model.predict(
                    frame, 
                    device=self.device, 
                    verbose=False, 
                    conf=0.3,
                    classes=[x for x in range(1, 80)]  # Exclude person
                )
                
                objects = []
                for result in results:
                    if result.boxes is None:
                        continue
                    
                    for box in result.boxes:
                        obj_box = box.xyxy[0].cpu().numpy()
                        obj_class = int(box.cls[0])
                        obj_conf = float(box.conf[0])
                        obj_name = self.COCO_CLASSES.get(obj_class, f"object_{obj_class}")
                        
                        objects.append({
                            'box': obj_box,
                            'class': obj_class,
                            'name': obj_name,
                            'conf': obj_conf,
                            'center': ((obj_box[0] + obj_box[2]) / 2, (obj_box[1] + obj_box[3]) / 2)
                        })
                
                self.cached_objects = objects
                self.cached_objects_frame = self.frame_counter
                
            except Exception:
                pass
        
        return self.cached_objects
    
    def check_person_holding_object(self, keypoints, person_box, objects):
        """
        Check if THIS specific person is holding an object.
        Returns: (is_holding, object_info)
        """
        try:
            left_wrist = keypoints[self.KEYPOINTS['left_wrist']]
            right_wrist = keypoints[self.KEYPOINTS['right_wrist']]
            
            # Distance threshold based on processing resolution
            dist_threshold = 100 * (self.process_width / 960)
            
            for obj in objects:
                obj_center = obj['center']
                
                # Check if object is near either hand
                for wrist in [left_wrist, right_wrist]:
                    if wrist[2] < self.confidence_threshold:
                        continue
                    
                    dist = np.sqrt((wrist[0] - obj_center[0])**2 + (wrist[1] - obj_center[1])**2)
                    
                    if dist < dist_threshold:
                        # Also check if object is within person's bounding box (roughly)
                        if person_box is not None:
                            obj_cx, obj_cy = obj_center
                            # Expand person box slightly
                            px1, py1, px2, py2 = person_box
                            expand = 50
                            if px1 - expand <= obj_cx <= px2 + expand and py1 - expand <= obj_cy <= py2 + expand:
                                return True, obj
                        else:
                            return True, obj
                            
        except Exception:
            pass
        
        return False, None
    
    def draw_skeleton(self, frame, keypoints, color):
        """Draw pose skeleton with person's color"""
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
                cv2.circle(frame, (int(kpt[0]), int(kpt[1])), 3, color, -1)
        
        # Draw skeleton lines
        for start_idx, end_idx in skeleton:
            if (keypoints[start_idx][2] > self.confidence_threshold and 
                keypoints[end_idx][2] > self.confidence_threshold):
                start_point = (int(keypoints[start_idx][0]), int(keypoints[start_idx][1]))
                end_point = (int(keypoints[end_idx][0]), int(keypoints[end_idx][1]))
                cv2.line(frame, start_point, end_point, color, 2)
    
    def process_frame(self, frame):
        """Process a single frame"""
        self.frame_counter += 1
        alerts = []
        
        # Calculate FPS
        current_time = time.time()
        self.fps_history.append(1.0 / max(current_time - self.last_time, 0.001))
        self.last_time = current_time
        current_fps = sum(self.fps_history) / len(self.fps_history)
        
        original_h, original_w = frame.shape[:2]
        
        # Resize for processing
        if original_w != self.process_width or original_h != self.process_height:
            process_frame = cv2.resize(frame, (self.process_width, self.process_height))
        else:
            process_frame = frame.copy()
        
        # Detect all objects in frame
        objects = self.detect_objects(process_frame)
        
        # Run pose detection
        pose_results = self.pose_model.predict(
            process_frame, 
            device=self.device, 
            verbose=False, 
            conf=0.5
        )
        
        # Collect all person boxes for tracking
        all_person_boxes = []
        all_person_data = []  # (keypoints, result_idx, person_idx)
        
        for result_idx, result in enumerate(pose_results):
            if result.keypoints is None or len(result.keypoints.data) == 0:
                continue
            
            for person_idx, keypoints_data in enumerate(result.keypoints.data):
                keypoints = keypoints_data.cpu().numpy()
                
                person_box = None
                if result.boxes is not None and person_idx < len(result.boxes):
                    person_box = result.boxes[person_idx].xyxy[0].cpu().numpy()
                    all_person_boxes.append(person_box)
                    all_person_data.append((keypoints, person_box))
        
        # Update tracker to get consistent person IDs
        detection_to_track = self.tracker.update(all_person_boxes)
        
        # Process each tracked person
        for det_idx, (keypoints, person_box) in enumerate(all_person_data):
            track_id = detection_to_track.get(det_idx)
            if track_id is None:
                continue
            
            # Get person's unique color
            person_color = self._get_person_color(track_id)
            
            # Get person state
            state = self.person_states[track_id]
            if state['color'] is None:
                state['color'] = person_color
            
            # Detect pocket regions
            pockets = self.detect_pocket_region(keypoints)
            
            # Check if THIS person is holding an object
            is_holding, held_obj = self.check_person_holding_object(keypoints, person_box, objects)
            
            # Update holding state for THIS person
            if is_holding and held_obj:
                state['holding_object'] = True
                state['held_object_name'] = held_obj['name']
                state['held_object_box'] = held_obj['box']
                state['object_held_frames'] = self.object_memory_frames  # Reset memory
            else:
                # Decay memory but remember for a while
                if state['object_held_frames'] > 0:
                    state['object_held_frames'] -= 1
                else:
                    state['holding_object'] = False
                    state['held_object_name'] = None
                    state['held_object_box'] = None
            
            # Check if hand is in pocket
            hand_in_pocket, hand_side, pocket_idx = self.check_hand_in_pocket(keypoints, pockets)
            
            # ALERT: Only if THIS person was holding object AND puts hand in pocket
            if hand_in_pocket and state['holding_object']:
                state['hand_in_pocket'] = True
                state['hand_in_pocket_frames'] += 1
            else:
                state['hand_in_pocket'] = False
                state['hand_in_pocket_frames'] = 0
            
            # Draw visualization for this person
            self.draw_skeleton(process_frame, keypoints, person_color)
            
            # Draw person bounding box with ID
            if person_box is not None:
                x1, y1, x2, y2 = map(int, person_box)
                
                # Box color based on state
                if state['hand_in_pocket'] and state['holding_object']:
                    box_color = (0, 0, 255)  # Red - ALERT
                    thickness = 3
                elif state['holding_object']:
                    box_color = (0, 165, 255)  # Orange - holding object
                    thickness = 2
                else:
                    box_color = person_color  # Normal
                    thickness = 2
                
                cv2.rectangle(process_frame, (x1, y1), (x2, y2), box_color, thickness)
                
                # Draw person ID label
                label = f"Person #{track_id}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(process_frame, (x1, y1 - 25), (x1 + label_size[0] + 10, y1), person_color, -1)
                cv2.putText(process_frame, label, (x1 + 5, y1 - 8),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Show holding status
                if state['holding_object']:
                    hold_text = f"HOLDING: {state['held_object_name']}"
                    cv2.putText(process_frame, hold_text, (x1, y2 + 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            
            # Draw pocket regions
            for p_idx, pocket in enumerate(pockets):
                if hand_in_pocket and p_idx == pocket_idx and state['holding_object']:
                    color = (0, 0, 255)  # Red - hand in pocket with object
                    thickness = 3
                elif state['holding_object']:
                    color = (0, 165, 255)  # Orange - has object
                    thickness = 2
                else:
                    color = (0, 255, 255)  # Yellow - normal
                    thickness = 1
                
                cv2.rectangle(process_frame, (pocket[0], pocket[1]), (pocket[2], pocket[3]), color, thickness)
            
            # Draw held object box
            if state['holding_object'] and state['held_object_box'] is not None:
                obj_box = state['held_object_box']
                cv2.rectangle(process_frame, 
                            (int(obj_box[0]), int(obj_box[1])), 
                            (int(obj_box[2]), int(obj_box[3])), 
                            (0, 255, 255), 2)
            
            # Trigger alert
            if (state['hand_in_pocket'] and state['holding_object'] and
                current_time - state['last_alert_time'] > self.alert_cooldown):
                
                state['last_alert_time'] = current_time
                
                alerts.append({
                    'person_id': track_id,
                    'hand_side': hand_side,
                    'object_name': state['held_object_name'],
                    'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
                })
                
                # Draw prominent alert banner
                alert_text = f"!!! THEFT ALERT - PERSON #{track_id} - {hand_side.upper()} HAND IN POCKET !!!"
                cv2.rectangle(process_frame, (0, 0), (process_frame.shape[1], 60), (0, 0, 255), -1)
                cv2.putText(process_frame, alert_text, 
                          (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 
                          0.7, (255, 255, 255), 2)
                
                object_text = f"Object: {state['held_object_name']}"
                cv2.putText(process_frame, object_text,
                          (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                          0.6, (255, 255, 255), 2)
        
        # Draw FPS and info panel
        info_y = process_frame.shape[0] - 10
        cv2.putText(process_frame, f"FPS: {current_fps:.1f}", 
                  (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(process_frame, f"Persons: {len(all_person_data)} | Objects: {len(objects)}", 
                  (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Draw legend for persons currently holding objects
        legend_y = 80
        for track_id, state in self.person_states.items():
            if state['holding_object'] and track_id in detection_to_track.values():
                color = self._get_person_color(track_id)
                status = "⚠️ IN POCKET!" if state['hand_in_pocket'] else "tracking..."
                text = f"Person #{track_id}: {state['held_object_name']} - {status}"
                cv2.putText(process_frame, text, (10, legend_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                legend_y += 22
        
        return process_frame, alerts


def main():
    parser = argparse.ArgumentParser(description="Shoplifting Detection System v2 (Per-Person Tracking)")
    parser.add_argument("--source", type=str, default="0", 
                       help="Video source: 0 for webcam, path to video, or RTSP URL")
    parser.add_argument("--device", type=str, default="cuda", 
                       help="Device: 'cuda' or 'cpu'")
    parser.add_argument("--output", type=str, default=None, 
                       help="Path to save output video")
    parser.add_argument("--display", action="store_true", 
                       help="Display video window")
    parser.add_argument("--process-width", type=int, default=960,
                       help="Processing width (default: 960)")
    parser.add_argument("--process-height", type=int, default=540,
                       help="Processing height (default: 540)")
    parser.add_argument("--display-width", type=int, default=1280,
                       help="Display window width (default: 1280)")
    parser.add_argument("--skip-frames", type=int, default=0,
                       help="Skip N frames between processing")
    parser.add_argument("--skip-object-frames", type=int, default=2,
                       help="Run object detection every N frames (default: 2)")
    
    args = parser.parse_args()
    
    print(f"[INFO] Initializing Shoplifting Detector v2...")
    print(f"[INFO] Processing resolution: {args.process_width}x{args.process_height}")
    print(f"[INFO] Features: Per-person tracking, Object association, ID in alerts")
    
    detector = ShopliftingDetector(
        device=args.device,
        process_width=args.process_width,
        process_height=args.process_height,
        skip_object_detection_frames=args.skip_object_frames
    )
    
    # Open video source
    print(f"[INFO] Opening video source: {args.source}")
    
    is_rtsp = isinstance(args.source, str) and args.source.startswith('rtsp')
    
    if args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
    elif is_rtsp:
        print("[INFO] Using threaded RTSP capture...")
        cap = RTSPVideoCapture(args.source)
        cap.start()
    else:
        cap = cv2.VideoCapture(args.source)
    
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {args.source}")
        return
    
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"[INFO] Source: {width}x{height} @ {fps}fps")
    print(f"[INFO] Device: {args.device}")
    print("[INFO] Press 'q' to quit, 's' for screenshot")
    
    # Video writer
    out = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(args.output, fourcc, fps, (args.process_width, args.process_height))
        print(f"[INFO] Recording to: {args.output}")
    
    frame_count = 0
    process_count = 0
    start_time = time.time()
    
    # Display window
    display_width = args.display_width
    display_height = int(args.process_height * (display_width / args.process_width))
    
    if args.display or args.source == "0":
        cv2.namedWindow("Shoplifting Detection v2", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Shoplifting Detection v2", display_width, display_height)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                if is_rtsp:
                    continue
                break
            
            frame_count += 1
            
            if args.skip_frames > 0 and frame_count % (args.skip_frames + 1) != 0:
                continue
            
            process_count += 1
            
            # Process frame
            processed_frame, alerts = detector.process_frame(frame)
            
            # Print alerts with person ID
            for alert in alerts:
                print(f"\n{'='*70}")
                print(f"🚨 [THEFT ALERT] {alert['timestamp']}")
                print(f"{'='*70}")
                print(f"   👤 PERSON ID: #{alert['person_id']}")
                print(f"   🖐️  Hand: {alert['hand_side'].upper()}")
                print(f"   📦 Object: {alert['object_name']}")
                print(f"   ⚠️  Action: Hand entered pocket while holding object!")
                print(f"{'='*70}\n")
            
            # Status update
            if process_count % 60 == 0:
                elapsed = time.time() - start_time
                current_fps = process_count / elapsed
                print(f"[INFO] Processed: {process_count} | FPS: {current_fps:.1f}")
            
            if out is not None:
                out.write(processed_frame)
            
            if args.display or args.source == "0":
                cv2.imshow("Shoplifting Detection v2", processed_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    filename = f"shoplifting_v2_{int(time.time())}.jpg"
                    cv2.imwrite(filename, processed_frame)
                    print(f"[INFO] Screenshot saved: {filename}")
    
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    
    finally:
        cap.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()
        
        total_time = time.time() - start_time
        print(f"\n{'='*70}")
        print(f"[INFO] Processed {process_count} frames in {total_time:.2f}s")
        print(f"[INFO] Average FPS: {process_count/max(total_time, 0.001):.2f}")
        print(f"{'='*70}")


if __name__ == "__main__":
    main()
