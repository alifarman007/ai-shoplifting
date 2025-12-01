import cv2
import mediapipe as mp
from ultralytics import YOLO
import numpy as np
import threading
import time

# --- CORRECTED Asynchronous Video Stream Class ---
class VideoStream:
    """Read video frames in a separate thread to maximize FPS."""
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
        if not self.stream.isOpened():
            raise IOError(f"Cannot open video source {src}")
        
        # Initialize frame buffer and control flag
        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False
        
        # Start the thread
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True # Allows program to exit even if thread is running
        self.thread.start()

    def update(self):
        """Continuously read frames in the background."""
        while not self.stopped:
            (self.grabbed, frame) = self.stream.read()
            if not self.grabbed:
                # If we fail to read a frame (end of file/stream), set stop flag
                self.stop()
                return
            self.frame = frame

    def read(self):
        """Return the latest frame and grabbed status."""
        return self.frame, self.grabbed

    def stop(self):
        """Signal the thread to stop and release resources."""
        self.stopped = True
        # NOTE: We DO NOT call self.thread.join() here, because the main thread 
        # calls stop(), and the worker thread (the one calling update) might 
        # also call stop(), which would cause the deadlock.
        print("Video Stream Stopping...")

# --- Configuration (Your existing setup) ---
VIDEO_SOURCE = 0

# --- OPTIMIZATION 1: YOLOv11 Nano Model ---
YOLO_MODEL_PATH = 'C:\Python_Projects\Shoplifting-ai-with-yolo-pose\yolo11n-pose.pt'
YOLO_DEVICE = 'cuda:0' 

# --- OPTIMIZATION 2: Target Resolution for Resize ---
TARGET_WIDTH = 640
TARGET_HEIGHT = 480 
TARGET_SIZE = (TARGET_WIDTH, TARGET_HEIGHT)

# Initialize YOLOv11 Pose Model
try:
    yolo_model = YOLO(YOLO_MODEL_PATH)
except Exception as e:
    print(f"Error loading YOLO model: {e}")
    exit()

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def run_combined_tracking():
    """Main function to handle video capture and processing."""
    # Initialize the asynchronous video stream
    try:
        vs = VideoStream(VIDEO_SOURCE)
    except IOError as e:
        print(e)
        return
    
    # Get initial frame properties for resizing logic
    initial_frame, initial_grabbed = vs.read()
    if not initial_grabbed:
         print("Error: Could not read initial frame from video source.")
         vs.stop()
         return
         
    original_width = initial_frame.shape[1]
    original_height = initial_frame.shape[0]
    
    # FPS calculation variables
    p_time = time.time()
    
    print(f"\nOriginal Resolution: {original_width}x{original_height}")
    print(f"Processing Resolution: {TARGET_WIDTH}x{TARGET_HEIGHT}\n")
    print("Starting processing loop. Press 'q' to exit.")

    while True:
        # Read the latest frame (non-blocking)
        frame, success = vs.read()
        
        if not success:
            # Check if the stream has stopped (end of video)
            if vs.stopped:
                 print("Video stream finished.")
                 break 
            # If not yet stopped but read failed (shouldn't happen with the fix), wait briefly
            time.sleep(0.01)
            continue
            
        # --- Resizing Logic: Only resize if the frame is too small ---
        # NOTE: Your file (464x832) is smaller in width than TARGET_WIDTH (640).
        # We must adjust the resizing logic to not upscale low-res files unless intended.
        
        frame_width = frame.shape[1]
        frame_height = frame.shape[0]
        
        # Only resize if the frame is larger than the target, OR if it matches the target
        if frame_width != TARGET_WIDTH or frame_height != TARGET_HEIGHT:
             # Using the aspect ratio of the input file might be better than rigid 640x480
             # For simplicity and speed, we will stick to the resize but check for small files
             
             # If the video is smaller than the target, we skip the resize or use the video's original size
             # Since YOLO/MediaPipe require input consistency, we must resize.
             # We only resize if the current frame size differs from TARGET_SIZE
             if frame_width != TARGET_WIDTH or frame_height != TARGET_HEIGHT:
                 frame = cv2.resize(frame, TARGET_SIZE, interpolation=cv2.INTER_LINEAR)


        # 1. Prepare frame for processing
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 2. Run YOLOv11 Pose (GPU)
        yolo_results = yolo_model(rgb_frame, device=YOLO_DEVICE, verbose=False)
        
        # 3. Run MediaPipe Hands (CPU)
        mp_results = hands.process(rgb_frame)

        # 4. Draw Results
        if yolo_results:
            annotated_frame = yolo_results[0].plot(conf=True, line_width=2) 
        else:
             annotated_frame = rgb_frame.copy()

        # Draw MediaPipe Hands (Finger Movement)
        if mp_results.multi_hand_landmarks:
            for hand_landmarks in mp_results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    annotated_frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
                    mp_drawing.DrawingSpec(color=(250, 44, 250), thickness=2, circle_radius=2)
                )
        
        # Calculate and Display FPS
        c_time = time.time()
        fps = 1 / (c_time - p_time)
        p_time = c_time
        
        # 5. Convert final annotated frame to BGR for OpenCV display
        display_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)
        
        cv2.putText(display_frame, f'FPS: {int(fps)}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 0), 2)
        cv2.imshow('Optimized (Asynchronous I/O)', display_frame)

        # Exit on 'q' press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    vs.stop()
    vs.stream.release() # Ensure stream is released manually as well
    cv2.destroyAllWindows()
    hands.close()

if __name__ == '__main__':
    print(f"Starting tracking with source: {VIDEO_SOURCE}")
    print(f"YOLOv11 Nano running on device: {YOLO_DEVICE}")
    print("MediaPipe Hands running on CPU.")
    run_combined_tracking()