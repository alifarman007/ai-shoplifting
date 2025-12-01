# steal_detect.py
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from pytorchvideo.models.hub import slowfast_r50
import argparse
from collections import deque

# -------------------------------
# Argument parser
# -------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--source", type=str, default="0", help="Video source: 0=webcam or path to video")
parser.add_argument("--device", type=str, default="cuda", help="Device to run models")
parser.add_argument("--clip_len", type=int, default=32, help="SlowFast clip length (frames)")
args = parser.parse_args()

# -------------------------------
# Load YOLOv11-pose
# -------------------------------
print("[INFO] Loading YOLOv11-pose...")
yolo = YOLO("yolo11m-pose.pt")  # local file in same folder

# -------------------------------
# Load SlowFast
# -------------------------------
print("[INFO] Loading SlowFast model...")
sf_model = slowfast_r50(pretrained=False)
sf_weights_path = "SLOWFAST_8x8_R50.pyth"  # local downloaded weights
sf_model.load_state_dict(torch.load(sf_weights_path))
sf_model = sf_model.eval().to(args.device)

# -------------------------------
# Utility functions
# -------------------------------
def hand_in_pocket(pose):
    """
    Simple heuristic: hand keypoints near hip keypoints
    pose: numpy array of shape [num_keypoints, 3] -> x, y, confidence
    """
    # YOLO-pose keypoints: 5=right hand, 6=left hand, 11=right hip, 12=left hip (example mapping)
    try:
        rh = pose[5][:2]
        lh = pose[6][:2]
        rhip = pose[11][:2]
        lhip = pose[12][:2]
        rh_dist = np.linalg.norm(rh - rhip)
        lh_dist = np.linalg.norm(lh - lhip)
        threshold = 0.12  # normalized distance
        if rh_dist < threshold or lh_dist < threshold:
            return True
    except:
        return False
    return False

# -------------------------------
# Video source setup
# -------------------------------
if args.source.isdigit():
    src = int(args.source)
else:
    src = args.source
cap = cv2.VideoCapture(src)

# -------------------------------
# Frame buffer for SlowFast
# -------------------------------
frame_buffer = deque(maxlen=args.clip_len)

# -------------------------------
# Main loop
# -------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]

    # 1) YOLOv11-pose inference
    results = yolo.predict(frame, device=args.device, verbose=False)

    pocket_alert = False

    for res in results:
        if hasattr(res, "keypoints") and res.keypoints is not None:
            keypoints = res.keypoints.cpu().numpy()  # shape [num_keypoints, 3]
            if hand_in_pocket(keypoints):
                pocket_alert = True
            # Draw skeleton
            for kpt in keypoints:
                px, py = kpt[0], kpt[1]  # ignore confidence
                cv2.circle(frame, (int(px), int(py)), 3, (0, 255, 0), -1)

    # 2) SlowFast action recognition (optional)
    frame_buffer.append(cv2.resize(frame, (224, 224)))  # resize for model

    if len(frame_buffer) == args.clip_len:
        clip = np.array(frame_buffer).astype(np.float32)
        clip = torch.from_numpy(clip).permute(3,0,1,2).unsqueeze(0)  # [B,C,T,H,W]
        clip = clip.to(args.device)
        with torch.no_grad():
            out = sf_model(clip)
            action_label = torch.argmax(out, dim=1).item()
        cv2.putText(frame, f"Action: {action_label}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    # 3) Pocket alert
    if pocket_alert:
        cv2.putText(frame, "ALERT: Hand in Pocket!", (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
        print("[ALERT] Hand in pocket detected!")

    # 4) Display
    cv2.imshow("StealDetect", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
