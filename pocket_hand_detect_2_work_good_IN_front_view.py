import argparse
import cv2
import mediapipe as mp
from ultralytics import YOLO
import numpy as np
import sys

class PocketBehaviorDetector:
    def __init__(self, source, model_path, device, display_output):
        self.source = source
        self.device = device
        self.display_output = display_output
        
        # --- Constants ---
        self.TARGET_WIDTH = 640
        self.TARGET_HEIGHT = 480
        
        # --- TUNING: POCKET REGION SCALES ---
        self.POCKET_WIDTH_SCALE = 1.3
        self.POCKET_HEIGHT_SCALE = 0.85 
        self.POCKET_OFFSET_X = 0.2
        
        # 🔑 TUNABLE: Controls vertical anchor point of the pocket box.
        # Negative value (e.g., -0.05) moves the top edge ABOVE the hip keypoint.
        # Positive value (e.g., 0.1) moves the top edge BELOW the hip keypoint.
        self.POCKET_START_Y_OFFSET_FACTOR = -0.05 
        
        # 🔑 TUNABLE: Distance (in pixels) the YOLO wrist can be AWAY from the pocket box 
        # and still be considered "close enough" to trigger the occlusion check.
        self.YOLO_PROXIMITY_BUFFER_PIXELS = 30  
        
        # --- TUNING: SMOOTHING ---
        self.TRIGGER_FRAMES = 3 
        
        # --- State Tracking ---
        self.person_history = {}

        # --- Initialize Models ---
        print(f"[INFO] Loading YOLO model: {model_path} on {device}...")
        try:
            self.yolo_model = YOLO(model_path) 
        except Exception as e:
            print(f"[ERROR] Failed to load YOLO model: {e}")
            sys.exit(1)

        print("[INFO] Loading MediaPipe Hands...")
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=6, 
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )
        self.mp_drawing = mp.solutions.drawing_utils

        # Skeleton connections for visualization (YOLO Pose)
        self.SKELETON_LINKS = [
            (5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16),
            (5, 6), (11, 12), (5, 11), (6, 12)
        ]

    def get_pocket_rect(self, hip, knee, hip_width, is_left_side):
        """Calculates the pocket region anchored at the hip/waist."""
        if knee[0] == 0 and knee[1] == 0:
            leg_length = hip_width * 3.0 
        else:
            leg_length = np.linalg.norm(np.array(hip) - np.array(knee))

        pocket_w = hip_width * self.POCKET_WIDTH_SCALE
        pocket_h = leg_length * self.POCKET_HEIGHT_SCALE
        
        if is_left_side:
            center_x = hip[0] + (hip_width * self.POCKET_OFFSET_X)
        else:
            center_x = hip[0] - (hip_width * self.POCKET_OFFSET_X)
            
        y_hip = hip[1] 

        x1 = int(center_x - (pocket_w / 2))
        
        # 🟢 ANCHOR CHANGE: y1 uses the negative offset to start ABOVE the hip.
        y1 = int(y_hip + (pocket_h * self.POCKET_START_Y_OFFSET_FACTOR)) 
        
        x2 = int(center_x + (pocket_w / 2))
        
        y2 = int(y1 + pocket_h)

        return x1, y1, x2, y2

    def is_point_in_or_near_box(self, point, box, buffer_pixels):
        """Checks if a point is inside the box OR within a buffer distance of the box."""
        px, py = point
        x1, y1, x2, y2 = box
        
        # Check if the point is within the *expanded* box boundary
        return (x1 - buffer_pixels) <= px <= (x2 + buffer_pixels) and \
               (y1 - buffer_pixels) <= py <= (y2 + buffer_pixels)

    def is_point_in_box(self, point, box):
        """Helper function to check if a (x, y) point is strictly within a bounding box."""
        px, py = point
        x1, y1, x2, y2 = box
        return x1 <= px <= x2 and y1 <= py <= y2

    def draw_skeleton(self, frame, kps):
        """Draws the YOLO pose skeleton for visualization."""
        for link in self.SKELETON_LINKS:
            idx1, idx2 = link
            if idx1 < len(kps) and idx2 < len(kps):
                pt1 = tuple(map(int, kps[idx1]))
                pt2 = tuple(map(int, kps[idx2]))
                if pt1[0] > 0 and pt2[0] > 0:
                    cv2.line(frame, pt1, pt2, (200, 100, 200), 2)
        for i, kp in enumerate(kps):
            if kp[0] > 0:
                color = (0, 255, 0) if i > 10 else (0, 0, 255)
                cv2.circle(frame, (int(kp[0]), int(kp[1])), 3, color, -1)

    def run(self):
        video_src = int(self.source) if self.source.isdigit() else self.source
        cap = cv2.VideoCapture(video_src)

        if not cap.isOpened():
            print(f"[ERROR] Could not open source")
            return

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.resize(frame, (self.TARGET_WIDTH, self.TARGET_HEIGHT))
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            annotated_frame = frame.copy()

            # 1. YOLO Tracking
            yolo_results = self.yolo_model.track(frame, persist=True, device=self.device, verbose=False, classes=[0])

            # 2. MediaPipe Hands
            mp_results = self.hands.process(rgb_frame)
            
            all_mp_keypoints = []
            
            if mp_results.multi_hand_landmarks:
                for hand_lms in mp_results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(annotated_frame, hand_lms, self.mp_hands.HAND_CONNECTIONS)
                    h, w, _ = frame.shape
                    
                    for lm in hand_lms.landmark:
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        all_mp_keypoints.append((cx, cy))


            # HUD Counters
            count_in_pocket = 0
            count_pulled_out = 0

            # 3. Logic Per Person
            if yolo_results and yolo_results[0].boxes and yolo_results[0].boxes.id is not None:
                boxes = yolo_results[0].boxes.xyxy.cpu().numpy()
                track_ids = yolo_results[0].boxes.id.int().cpu().numpy()
                keypoints = yolo_results[0].keypoints.xy.cpu().numpy()

                for i, track_id in enumerate(track_ids):
                    # --- Initialize State ---
                    if track_id not in self.person_history:
                        self.person_history[track_id] = {
                            'ever_in_pocket': False,
                            'consecutive_in_frames': 0,
                            'current_status': 'Normal'
                        }

                    kps = keypoints[i]
                    self.draw_skeleton(annotated_frame, kps)

                    # Get Joints (YOLO Keypoints)
                    l_hip, r_hip = kps[11], kps[12]
                    l_knee, r_knee = kps[13], kps[14]
                    l_wrist, r_wrist = kps[9], kps[10] 

                    if l_hip[0] == 0 or r_hip[0] == 0:
                        continue

                    # Define Pocket Boxes
                    hip_width = np.linalg.norm(l_hip - r_hip)
                    l_pocket_box = self.get_pocket_rect(l_hip, l_knee, hip_width, is_left_side=True)
                    r_pocket_box = self.get_pocket_rect(r_hip, r_knee, hip_width, is_left_side=False)

                    # Draw Pockets (Yellow Debug)
                    cv2.rectangle(annotated_frame, (l_pocket_box[0], l_pocket_box[1]), (l_pocket_box[2], l_pocket_box[3]), (0, 255, 255), 1)
                    cv2.rectangle(annotated_frame, (r_pocket_box[0], r_pocket_box[1]), (r_pocket_box[2], r_pocket_box[3]), (0, 255, 255), 1)

                    # --- CORE DETECTION LOGIC (Hybrid: Proximity + Occlusion) ---
                    
                    # Step 1: Check if YOLO Wrist is CLOSE TO or inside the pocket region (PROXIMITY CHECK)
                    # Uses the new is_point_in_or_near_box function with the defined buffer.
                    yolo_wrist_in_proximity = (l_wrist[0] > 0 and self.is_point_in_or_near_box(l_wrist, l_pocket_box, self.YOLO_PROXIMITY_BUFFER_PIXELS)) or \
                                              (r_wrist[0] > 0 and self.is_point_in_or_near_box(r_wrist, r_pocket_box, self.YOLO_PROXIMITY_BUFFER_PIXELS))

                    # Step 2: Check if ANY MediaPipe keypoint is visible inside the pocket region (STRICTLY INSIDE)
                    mp_visible_in_pocket = False
                    for mp_pt in all_mp_keypoints:
                        if self.is_point_in_box(mp_pt, l_pocket_box) or self.is_point_in_box(mp_pt, r_pocket_box):
                            mp_visible_in_pocket = True
                            break
                    
                    # Step 3: Combine Conditions
                    # Hand is "in pocket" IF (YOLO Wrist is close) AND (MP hand is occluded/absent from the area)
                    raw_detected_in_frame = yolo_wrist_in_proximity and (not mp_visible_in_pocket)

                    # --- Smoothing / Hysteresis ---
                    history = self.person_history[track_id]
                    
                    if raw_detected_in_frame:
                        history['consecutive_in_frames'] += 1
                    else:
                        history['consecutive_in_frames'] = 0

                    # --- State Machine ---
                    
                    if history['consecutive_in_frames'] >= self.TRIGGER_FRAMES:
                        history['current_status'] = "Hand in Pocket"
                        history['ever_in_pocket'] = True
                    
                    elif history['ever_in_pocket'] and history['consecutive_in_frames'] < self.TRIGGER_FRAMES:
                        history['current_status'] = "Hand Pulled Out"
                        
                    elif not history['ever_in_pocket']:
                        history['current_status'] = "Normal"

                    # --- Update Counters for HUD ---
                    if history['current_status'] == "Hand in Pocket":
                        count_in_pocket += 1
                    elif history['current_status'] == "Hand Pulled Out":
                        count_pulled_out += 1

                    # --- Visuals ---
                    x1, y1, x2, y2 = map(int, boxes[i])
                    
                    color = (0, 0, 255) if history['ever_in_pocket'] else (0, 255, 0)
                    
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    
                    label_text = f"ID:{track_id} {history['current_status']}"
                    
                    (w, h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(annotated_frame, (x1, y1 - 25), (x1 + w, y1), color, -1)
                    cv2.putText(annotated_frame, label_text, (x1, y1 - 5), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # --- Top HUD ---
            cv2.rectangle(annotated_frame, (0, 0), (self.TARGET_WIDTH, 50), (0, 0, 0), -1)
            cv2.putText(annotated_frame, f"Hand In Pocket: {count_in_pocket}", 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2) 
            cv2.putText(annotated_frame, f"Hand Pulled Out: {count_pulled_out}", 
                        (300, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            if self.display_output:
                cv2.imshow('Advanced Pocket Detector', annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        self.hands.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str, default='0')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--display', action='store_true')
    args = parser.parse_args()
    
    args.display = True 
    
    detector = PocketBehaviorDetector(args.source, 'C:\Python_Projects\Shoplifting-ai-with-yolo-pose\yolo11n-pose.pt', args.device, args.display)
    detector.run()