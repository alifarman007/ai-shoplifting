import cv2
import torch
import sys
from ultralytics import YOLO
from pathlib import Path

def resize_frame(frame, target_height=480):
    """
    Resizes frame to target_height if it exceeds it, maintaining aspect ratio.
    Greatly improves FPS on 4K/High-Res sources.
    """
    h, w = frame.shape[:2]
    if h > target_height:
        scale = target_height / h
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return frame

def run_inference(source, model_path='best.pt'):
    # --- 1. Hardware & Model Setup ---
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"--- YOLO11 System Check ---")
    print(f"Device: {device.upper()}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    try:
        # Load your custom YOLO11 model
        print(f"Loading YOLO11 model: {model_path}...")
        model = YOLO(model_path) 
        model.to(device)
    except Exception as e:
        print(f"CRITICAL ERROR: Could not load model '{model_path}'.\nDetails: {e}")
        return

    # --- 2. Determine Source Type (Image vs Video) ---
    is_image = False
    video_cap = None
    
    # Check if source is an image file
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    if str(source).lower().endswith(image_extensions):
        is_image = True
        frame = cv2.imread(source)
        if frame is None:
            print(f"Error: Could not read image file '{source}'")
            return
    else:
        # It's a video, webcam (0), or RTSP stream
        # Handle numeric webcam ID
        if str(source).isdigit():
            source = int(source)
        
        video_cap = cv2.VideoCapture(source)
        if not video_cap.isOpened():
            print(f"Error: Could not open video source '{source}'.")
            return
        print("Video stream started. Press 'q' to exit.")

    # --- 3. Main Processing Loop ---
    try:
        while True:
            # If video, read next frame. If image, use the loaded frame (run once or wait)
            if not is_image:
                ret, frame = video_cap.read()
                if not ret:
                    print("End of stream.")
                    break
            
            # A. Resize for Performance (High FPS on 4K inputs)
            processed_frame = resize_frame(frame, target_height=480)

            # B. YOLO11 Inference
            # conf=0.5: threshold; stream=True: memory efficient for video
            results = model.predict(processed_frame, conf=0.5, device=device, verbose=False)
            result = results[0]

            # C. Visualization (Box + Class Name)
            # result.plot() automatically draws the bounding box and class name
            annotated_frame = result.plot()

            # D. Total Count Overlay
            total_trolleys = len(result.boxes)
            
            # Draw black background bar for text
            cv2.rectangle(annotated_frame, (0, 0), (250, 40), (0, 0, 0), -1)
            # Write text
            cv2.putText(
                annotated_frame,
                f"Total Trolleys: {total_trolleys}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255), # Yellow text
                2
            )

            # E. Display
            cv2.imshow("YOLO11 Trolley Detection", annotated_frame)

            # Control Logic
            if is_image:
                # If image, wait indefinitely until key press, then exit
                cv2.waitKey(0)
                break
            else:
                # If video, wait 1ms. If 'q' is pressed, break loop
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    except KeyboardInterrupt:
        print("\nStopping manually...")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
    finally:
        # Cleanup
        if video_cap:
            video_cap.release()
        cv2.destroyAllWindows()
        print("System closed.")

if __name__ == "__main__":
    # --- Configuration ---
    
    # Default source (Webcam)
    target_source = "0"
    
    # If user provides command line arg, use that instead
    # Example: python trolley_detect.py factory_cam.mp4
    if len(sys.argv) > 1:
        target_source = sys.argv[1]

    run_inference(target_source)