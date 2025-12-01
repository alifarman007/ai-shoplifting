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
        # NOTE: We now use a 'Body Scale' (Torso/Leg based), not just Hip Width.
        # These values are relative to that Body Scale.
        self.POCKET_WIDTH_SCALE = 0.6    # Width relative to Torso Height/Leg Length
        self.POCKET_HEIGHT_SCALE = 0.6   # Height relative to Torso Height/Leg Length
        
        # Anchor offsets
        self.POCKET_START_Y_OFFSET_FACTOR = -0.05 
        
        # Buffer for YOLO Wrist Proximity (in pixels)
        self.YOLO_PROXIMITY_BUFFER_PIXELS = 40  
        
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

        # Skeleton connections (YOLO Pose)
        self.SKELETON_LINKS = [
            (5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16),
            (5, 6), (11, 12), (5, 11), (6, 12)
        ]

    def get_body_scale(self, kps):
        """
        Determines a robust scale factor for the person regardless of view (Front/Side).
        Retains accuracy even if hip_width is near zero (side view).
        """
        # Keypoints: 5=LSh, 6=RSh, 11=LHip, 12=RHip, 13=LKnee, 14=RKnee
        l_sh, r_sh = kps[5], kps[6]
        l_hip, r_hip = kps[11], kps[12]
        l_knee, r_knee = kps[13], kps[14]

        # 1. Calculate Torso Heights (Shoulder to Hip)
        torso_h_l = np.linalg.norm(l_sh - l_hip) if l_sh[0]>0 and l_hip[0]>0 else 0
        torso_h_r = np.linalg.norm(r_sh - r_hip) if r_sh[0]>0 and r_hip[0]>0 else 0
        
        # 2. Calculate Leg Lengths (Hip to Knee)
        leg_l_l = np.linalg.norm(l_hip - l_knee) if l_hip[0]>0 and l_knee[0]>0 else 0
        leg_l_r = np.linalg.norm(r_hip - r_knee) if r_hip[0]>0 and r_knee[0]>0 else 0
        
        # 3. Calculate Hip Width
        hip_w = np.linalg.norm(l_hip - r_hip) if l_hip[0]>0 and r_hip[0]>0 else 0

        # ROBUST SCALE: Use the maximum dimension available.
        # In side view, hip_w is small, but torso/leg is large.
        # In front view, all are valid.
        scale = max(hip_w * 1.5, torso_h_l, torso_h_r, leg_l_l * 0.8, leg_l_r * 0.8)
        
        # Fallback if detection is very poor
        if scale == 0: scale = 100 
            
        return scale

    def get_pocket_rect(self, hip, scale, is_left_side, is_side_view):
        """
        Calculates pocket region using the robust Body Scale.
        Adjusts position based on whether it's a side view or front view.
        """
        pocket_w = scale * self.POCKET_WIDTH_SCALE
        pocket_h = scale * self.POCKET_HEIGHT_SCALE
        
        y_hip = hip[1] 

        # --- X-AXIS LOGIC ---
        if is_side_view:
            # In side view, the pocket is roughly centered on the hip line
            center_x = hip[0] 
        else:
            # In front/back view, push pockets out to the sides
            offset = scale * 0.3 # Push out by 30% of body scale
            if is_left_side:
                center_x = hip[0] + offset
            else:
                center_x = hip[0] - offset

        # --- Y-AXIS LOGIC ---
        # Anchor Top (y1) slightly relative to hip
        y1 = int(y_hip + (pocket_h * self.POCKET_START_Y_OFFSET_FACTOR))
        y2 = int(y1 + pocket_h)
        
        x1 = int(center_x - (pocket_w / 2))
        x2 = int(center_x + (pocket_w / 2))

        return x1, y1, x2, y2

    def is_point_in_or_near_box(self, point, box, buffer_pixels):
        px, py = point
        x1, y1, x2, y2 = box
        return (x1 - buffer_pixels) <= px <= (x2 + buffer_pixels) and \
               (y1 - buffer_pixels) <= py <= (y2 + buffer_pixels)

    def is_point_in_box(self, point, box):
        px, py = point
        x1, y1, x2, y2 = box
        return x1 <= px <= x2 and y1 <= py <= y2

    def draw_skeleton(self, frame, kps):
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
                    if track_id not in self.person_history:
                        self.person_history[track_id] = {'ever_in_pocket': False, 'consecutive_in_frames': 0, 'current_status': 'Normal'}

                    kps = keypoints[i]
                    self.draw_skeleton(annotated_frame, kps)

                    # Get Joints
                    l_hip, r_hip = kps[11], kps[12]
                    l_wrist, r_wrist = kps[9], kps[10]

                    if l_hip[0] == 0 or r_hip[0] == 0:
                        continue
                    
                    # --- ROBUST VIEW DETECTION ---
                    # Calculate Robust Body Scale (Works for Front/Side/Back)
                    body_scale = self.get_body_scale(kps)
                    
                    # Determine View (Side vs Front) based on Hip Width vs Body Scale
                    hip_width_pixels = np.linalg.norm(l_hip - r_hip)
                    # If hip width is very small relative to body scale (e.g., < 20%), it's a Side View
                    is_side_view = hip_width_pixels < (body_scale * 0.25)
                    
                    # --- GENERATE POCKET BOXES ---
                    # Pass the 'body_scale' and 'is_side_view' flag to logic
                    l_pocket_box = self.get_pocket_rect(l_hip, body_scale, is_left_side=True, is_side_view=is_side_view)
                    r_pocket_box = self.get_pocket_rect(r_hip, body_scale, is_left_side=False, is_side_view=is_side_view)

                    # Draw Pockets (Yellow Debug)
                    cv2.rectangle(annotated_frame, (l_pocket_box[0], l_pocket_box[1]), (l_pocket_box[2], l_pocket_box[3]), (0, 255, 255), 1)
                    cv2.rectangle(annotated_frame, (r_pocket_box[0], r_pocket_box[1]), (r_pocket_box[2], r_pocket_box[3]), (0, 255, 255), 1)

                    # --- CORE DETECTION LOGIC (Proximity + Occlusion) ---
                    
                    # 1. Proximity: Check if YOLO Wrist is near EITHER box
                    l_wrist_close = (l_wrist[0] > 0 and self.is_point_in_or_near_box(l_wrist, l_pocket_box, self.YOLO_PROXIMITY_BUFFER_PIXELS))
                    r_wrist_close = (r_wrist[0] > 0 and self.is_point_in_or_near_box(r_wrist, r_pocket_box, self.YOLO_PROXIMITY_BUFFER_PIXELS))
                    
                    wrist_in_proximity = l_wrist_close or r_wrist_close

                    # 2. Occlusion: Check if MediaPipe is visible in the RELEVANT box
                    mp_visible_in_pocket = False
                    
                    # If left wrist is close, check left pocket for MP points. 
                    # If right wrist is close, check right pocket.
                    if l_wrist_close:
                        for mp_pt in all_mp_keypoints:
                            if self.is_point_in_box(mp_pt, l_pocket_box):
                                mp_visible_in_pocket = True
                                break
                    
                    if r_wrist_close and not mp_visible_in_pocket:
                        for mp_pt in all_mp_keypoints:
                            if self.is_point_in_box(mp_pt, r_pocket_box):
                                mp_visible_in_pocket = True
                                break
                    
                    # 3. Trigger Condition
                    raw_detected_in_frame = wrist_in_proximity and (not mp_visible_in_pocket)

                    # --- Smoothing ---
                    history = self.person_history[track_id]
                    if raw_detected_in_frame:
                        history['consecutive_in_frames'] += 1
                    else:
                        history['consecutive_in_frames'] = 0

                    if history['consecutive_in_frames'] >= self.TRIGGER_FRAMES:
                        history['current_status'] = "Hand in Pocket"
                        history['ever_in_pocket'] = True
                    elif history['ever_in_pocket'] and history['consecutive_in_frames'] < self.TRIGGER_FRAMES:
                        history['current_status'] = "Hand Pulled Out"
                    elif not history['ever_in_pocket']:
                        history['current_status'] = "Normal"

                    # Counters & Visuals
                    if history['current_status'] == "Hand in Pocket": count_in_pocket += 1
                    elif history['current_status'] == "Hand Pulled Out": count_pulled_out += 1

                    x1, y1, x2, y2 = map(int, boxes[i])
                    color = (0, 0, 255) if history['ever_in_pocket'] else (0, 255, 0)
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    label = f"ID:{track_id} {history['current_status']}"
                    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(annotated_frame, (x1, y1 - 25), (x1 + w, y1), color, -1)
                    cv2.putText(annotated_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # HUD
            cv2.rectangle(annotated_frame, (0, 0), (self.TARGET_WIDTH, 50), (0, 0, 0), -1)
            cv2.putText(annotated_frame, f"Hand In Pocket: {count_in_pocket}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2) 
            cv2.putText(annotated_frame, f"Hand Pulled Out: {count_pulled_out}", (300, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            if self.display_output:
                cv2.imshow('Robust Pocket Detector', annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break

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