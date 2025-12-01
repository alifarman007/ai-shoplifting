"""
Shoplifting Detection System
Detects hand-in-pocket behavior using YOLOv11-pose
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
    This runs in a separate thread and always keeps the latest frame.
    """
    def __init__(self, source, buffer_size=2):
        self.source = source
        self.cap = None
        self.frame = None
        self.ret = False
        self.running = False
        self.lock = threading.Lock()
        self.buffer_size = buffer_size
        
        # Original video properties
        self.fps = 30
        self.width = 1920
        self.height = 1080
        
    def start(self):
        """Start the capture thread"""
        # Configure RTSP stream for low latency
        if isinstance(self.source, str) and self.source.startswith('rtsp'):
            # Use FFMPEG backend with optimized settings for RTSP
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            
            # RTSP optimizations
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)  # Minimal buffer
        else:
            self.cap = cv2.VideoCapture(self.source)
        
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video source: {self.source}")
        
        # Get original properties
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 30
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()
        
        # Wait for first frame
        time.sleep(0.5)
        return self
    
    def _reader(self):
        """Background thread that continuously reads frames"""
        while self.running:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret = ret
                self.frame = frame
            
            if not ret:
                time.sleep(0.01)
    
    def read(self):
        """Get the latest frame"""
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else None
    
    def release(self):
        """Stop the capture thread and release resources"""
        self.running = False
        if hasattr(self, 'thread') and self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()
    
    def get(self, prop):
        """Get video capture property"""
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        elif prop == cv2.CAP_PROP_FRAME_WIDTH:
            return self.width
        elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return self.height
        return self.cap.get(prop) if self.cap else 0
    
    def isOpened(self):
        return self.cap is not None and self.cap.isOpened()


class ShopliftingDetector:
    def __init__(self, device='cuda', confidence_threshold=0.5,
                 process_width=960, process_height=540,
                 skip_object_detection_frames=2):
        """
        Initialize the shoplifting detection system
        
        Args:
            device: 'cuda' or 'cpu'
            confidence_threshold: Minimum confidence for pose detection
            process_width: Width for processing (smaller = faster)
            process_height: Height for processing (smaller = faster)
            skip_object_detection_frames: Run object detection every N frames (expensive)
        """
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.process_width = process_width
        self.process_height = process_height
        self.skip_object_detection_frames = skip_object_detection_frames
        
        # Load YOLOv11 models
        print("[INFO] Loading YOLOv11 models...")
        self.pose_model = YOLO("yolo11m-pose.pt")  # For pose detection
        self.object_model = YOLO("yolo11m.pt")     # For object detection
        
        # Warm up models
        print("[INFO] Warming up models...")
        dummy = np.zeros((self.process_height, self.process_width, 3), dtype=np.uint8)
        self.pose_model.predict(dummy, device=self.device, verbose=False)
        self.object_model.predict(dummy, device=self.device, verbose=False, classes=[x for x in range(1, 80)])
        print("[INFO] Models ready!")
        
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
        self.alert_threshold = 1  # INSTANT alert when hand enters pocket
        self.alert_cooldown = 3.0  # Seconds between alerts for same person
        self.min_object_hold_frames = 1  # Only 1 frame holding object needed
        
        # Frame counter for object detection scheduling
        self.frame_counter = 0
        
        # Cache last detected objects (persist between frames)
        self.cached_objects = []
        self.cached_objects_frame = 0
        self.object_cache_validity = 5  # Frames to keep object cache valid
        
        # FPS tracking
        self.fps_history = deque(maxlen=30)
        self.last_time = time.time()
        
        # Scale factors
        self.scale_x = 1.0
        self.scale_y = 1.0
        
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
                
                # Define pocket regions (below hips, slightly to the side)
                pocket_size = hip_width * 1.1
                pocket_height = hip_width * 0.9
                
                # OFFSET to start pocket region above hip point
                vertical_offset = hip_width * 0.3
            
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
        except Exception:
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
                        hand_angle_ok = ey <= wy + 20
                        
                        if hand_angle_ok:
                            return True, side, pocket_idx
        except Exception:
            pass
        
        return False, None, None
    
    def detect_held_objects(self, frame, person_box, keypoints, force_detect=False):
        """
        Detect if person is holding an object near their hands
        Uses caching to reduce computation
        """
        # Check if we should run object detection this frame
        should_detect = force_detect or (self.frame_counter % (self.skip_object_detection_frames + 1) == 0)
        
        # Use cached objects if available and recent
        if not should_detect and (self.frame_counter - self.cached_objects_frame) < self.object_cache_validity:
            objects = self.cached_objects
        else:
            # Run object detection
            try:
                results = self.object_model.predict(
                    frame, 
                    device=self.device, 
                    verbose=False, 
                    conf=0.3,
                    classes=[x for x in range(1, 80)]  # Exclude person class (0)
                )
                
                objects = []
                for result in results:
                    boxes = result.boxes
                    if boxes is None:
                        continue
                    
                    for box in boxes:
                        obj_box = box.xyxy[0].cpu().numpy()
                        obj_class = int(box.cls[0])
                        obj_conf = float(box.conf[0])
                        objects.append({
                            'box': obj_box,
                            'class': obj_class,
                            'conf': obj_conf
                        })
                
                # Update cache
                self.cached_objects = objects
                self.cached_objects_frame = self.frame_counter
                
            except Exception:
                objects = self.cached_objects
        
        # Check if any object is near hands
        try:
            left_wrist = keypoints[self.KEYPOINTS['left_wrist']]
            right_wrist = keypoints[self.KEYPOINTS['right_wrist']]
            
            for obj in objects:
                obj_box = obj['box']
                obj_center_x = (obj_box[0] + obj_box[2]) / 2
                obj_center_y = (obj_box[1] + obj_box[3]) / 2
                
                for wrist in [left_wrist, right_wrist]:
                    if wrist[2] < self.confidence_threshold:
                        continue
                    
                    # Scale distance threshold based on processing resolution
                    dist_threshold = 80 * (self.process_width / 960)
                    dist = np.sqrt((wrist[0] - obj_center_x)**2 + (wrist[1] - obj_center_y)**2)
                    
                    if dist < dist_threshold:
                        return True, obj_box
                        
        except Exception:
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
                cv2.circle(frame, (int(kpt[0]), int(kpt[1])), 3, (0, 255, 0), -1)
        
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
        self.frame_counter += 1
        alerts = []
        
        # Calculate FPS
        current_time = time.time()
        self.fps_history.append(1.0 / max(current_time - self.last_time, 0.001))
        self.last_time = current_time
        current_fps = sum(self.fps_history) / len(self.fps_history)
        
        original_h, original_w = frame.shape[:2]
        
        # Resize for processing (major speed improvement)
        if original_w != self.process_width or original_h != self.process_height:
            process_frame = cv2.resize(frame, (self.process_width, self.process_height))
            self.scale_x = original_w / self.process_width
            self.scale_y = original_h / self.process_height
        else:
            process_frame = frame.copy()
            self.scale_x = 1.0
            self.scale_y = 1.0
        
        # Run pose detection
        pose_results = self.pose_model.predict(
            process_frame, 
            device=self.device, 
            verbose=False, 
            conf=0.5
        )
        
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
                
                # Create unique person ID
                person_id = f"{idx}_{person_idx}"
                
                # Detect pocket regions
                pockets = self.detect_pocket_region(keypoints)
                
                # Check if holding object (uses caching)
                holding_object, obj_box = self.detect_held_objects(
                    process_frame, person_box, keypoints
                )
                
                # Check if hand is in pocket
                hand_in_pocket, hand_side, pocket_idx = self.check_hand_in_pocket(keypoints, pockets)
                
                # Update person state
                state = self.person_states[person_id]
                
                # SIMPLIFIED STATE MACHINE - INSTANT DETECTION
                if holding_object:
                    state['holding_object'] = True
                    state['object_held_time'] += 1
                else:
                    state['object_held_time'] = max(0, state['object_held_time'] - 1)
                    if state['object_held_time'] == 0:
                        state['holding_object'] = False
                
                # INSTANT ALERT if hand in pocket AND object was held
                if hand_in_pocket and state['holding_object']:
                    state['hand_in_pocket'] = True
                    state['hand_in_pocket_frames'] += 1
                    state['alert_frames'] = self.alert_threshold
                else:
                    state['hand_in_pocket'] = False
                    state['hand_in_pocket_frames'] = 0
                    state['alert_frames'] = 0
                
                # Draw visualization
                self.draw_skeleton(process_frame, keypoints)
                
                # Draw pocket regions with different colors
                for p_idx, pocket in enumerate(pockets):
                    if hand_in_pocket and p_idx == pocket_idx:
                        color = (0, 0, 255)  # Red when hand is inside
                        thickness = 3
                    elif state['holding_object']:
                        color = (0, 165, 255)  # Orange when holding object
                        thickness = 2
                    else:
                        color = (0, 255, 255)  # Yellow normally
                        thickness = 2
                    
                    cv2.rectangle(process_frame, (pocket[0], pocket[1]), (pocket[2], pocket[3]), color, thickness)
                    
                    label = "L-Pocket" if p_idx == 0 else "R-Pocket"
                    cv2.putText(process_frame, label, (pocket[0], pocket[1] - 5),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                
                # Draw object box if holding
                if holding_object and obj_box is not None:
                    cv2.rectangle(process_frame, 
                                (int(obj_box[0]), int(obj_box[1])), 
                                (int(obj_box[2]), int(obj_box[3])), 
                                (0, 255, 255), 2)
                    cv2.putText(process_frame, "HOLDING OBJECT!", 
                              (int(obj_box[0]), int(obj_box[1]) - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                
                # Show status indicators
                status_y = 60
                if state['holding_object']:
                    cv2.putText(process_frame, f"[TRACKING] Object Held", 
                              (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 
                              0.5, (0, 255, 255), 2)
                    status_y += 25
                
                if state['hand_in_pocket'] and state['holding_object']:
                    cv2.putText(process_frame, f"[CRITICAL] Hand in Pocket - {hand_side.upper()}", 
                              (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 
                              0.5, (0, 0, 255), 2)
                    status_y += 25
                
                # Trigger alert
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
                        cv2.rectangle(process_frame, 
                                    (int(person_box[0]), int(person_box[1])), 
                                    (int(person_box[2]), int(person_box[3])), 
                                    (0, 0, 255), 4)
                    
                    # Draw prominent alert
                    alert_text = f"!!! THEFT DETECTED - {hand_side.upper()} HAND IN POCKET !!!"
                    cv2.rectangle(process_frame, (0, 0), (process_frame.shape[1], 50), (0, 0, 255), -1)
                    cv2.putText(process_frame, alert_text, 
                              (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 
                              0.7, (255, 255, 255), 2)
        
        # Draw FPS
        cv2.putText(process_frame, f"FPS: {current_fps:.1f}", 
                  (process_frame.shape[1] - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                  0.7, (0, 255, 0), 2)
        
        return process_frame, alerts


def main():
    parser = argparse.ArgumentParser(description="Shoplifting Detection System (Optimized for 4K RTSP)")
    parser.add_argument("--source", type=str, default="0", 
                       help="Video source: 0 for webcam, path to video, or RTSP URL")
    parser.add_argument("--device", type=str, default="cuda", 
                       help="Device to run inference: 'cuda' or 'cpu'")
    parser.add_argument("--output", type=str, default=None, 
                       help="Path to save output video (optional)")
    parser.add_argument("--display", action="store_true", 
                       help="Display video window")
    parser.add_argument("--process-width", type=int, default=960,
                       help="Width for processing (default: 960, lower = faster)")
    parser.add_argument("--process-height", type=int, default=540,
                       help="Height for processing (default: 540, lower = faster)")
    parser.add_argument("--display-width", type=int, default=1280,
                       help="Display window width (default: 1280)")
    parser.add_argument("--skip-frames", type=int, default=0,
                       help="Skip N frames between processing (default: 0)")
    parser.add_argument("--skip-object-frames", type=int, default=2,
                       help="Run object detection every N frames (default: 2, higher = faster)")
    
    args = parser.parse_args()
    
    # Initialize detector
    print(f"[INFO] Initializing optimized shoplifting detector...")
    print(f"[INFO] Processing resolution: {args.process_width}x{args.process_height}")
    
    detector = ShopliftingDetector(
        device=args.device,
        process_width=args.process_width,
        process_height=args.process_height,
        skip_object_detection_frames=args.skip_object_frames
    )
    
    # Open video source with optimized capture for RTSP
    print(f"[INFO] Opening video source: {args.source}")
    
    is_rtsp = isinstance(args.source, str) and args.source.startswith('rtsp')
    
    if args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
    elif is_rtsp:
        print("[INFO] Using threaded RTSP capture for low latency...")
        cap = RTSPVideoCapture(args.source)
        cap.start()
    else:
        cap = cv2.VideoCapture(args.source)
    
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {args.source}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"[INFO] Source video: {width}x{height} @ {fps}fps")
    print(f"[INFO] Device: {args.device}")
    print("[INFO] Press 'q' to quit, 's' to save screenshot")
    
    # Setup video writer if output specified
    out = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(args.output, fourcc, fps, (args.process_width, args.process_height))
        print(f"[INFO] Recording to: {args.output}")
    
    frame_count = 0
    process_count = 0
    start_time = time.time()
    
    # Calculate display scale
    display_width = args.display_width
    display_scale = display_width / args.process_width
    display_height = int(args.process_height * display_scale)
    
    print(f"[INFO] Display window: {display_width}x{display_height}")
    
    # Create named window with resize capability
    if args.display or args.source == "0":
        cv2.namedWindow("Shoplifting Detection", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Shoplifting Detection", display_width, display_height)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                if is_rtsp:
                    continue
                break
            
            frame_count += 1
            
            # Skip frames if configured
            if args.skip_frames > 0 and frame_count % (args.skip_frames + 1) != 0:
                continue
            
            process_count += 1
            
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
            
            # Status update
            if process_count % 60 == 0:
                elapsed = time.time() - start_time
                current_fps = process_count / elapsed
                print(f"[INFO] Processed: {process_count} | FPS: {current_fps:.1f}")
            
            # Save frame if output specified
            if out is not None:
                out.write(processed_frame)
            
            # Display frame
            if args.display or args.source == "0":
                cv2.imshow("Shoplifting Detection", processed_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    filename = f"shoplifting_screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(filename, processed_frame)
                    print(f"[INFO] Screenshot saved: {filename}")
    
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    
    finally:
        # Cleanup
        cap.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()
        
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"[INFO] Processed {process_count} frames in {total_time:.2f}s")
        print(f"[INFO] Average FPS: {process_count/max(total_time, 0.001):.2f}")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
