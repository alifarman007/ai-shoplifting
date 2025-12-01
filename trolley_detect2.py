import cv2
import torch
import sys
from ultralytics import YOLO

def run_inference(source, model_path='best.pt'):
    # --- 1. SUPERCHARGED HARDWARE SETUP ---
    # Enable CuDNN benchmark for the best algorithm selection
    torch.backends.cudnn.benchmark = True
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"--- High-Performance System Check ---")
    print(f"Device: {device.upper()}")
    
    if device == 'cuda':
        # Get GPU properties
        gpu_name = torch.cuda.get_device_name(0)
        print(f"GPU: {gpu_name}")
        print("Activiting FP16 (Half-Precision) for 2x Speed...")
    else:
        print("WARNING: Running on CPU. This will be slow.")

    try:
        # Load model
        print(f"Loading model: {model_path}...")
        model = YOLO(model_path)
        model.to(device)
    except Exception as e:
        print(f"CRITICAL ERROR: Could not load model. {e}")
        return

    # --- 2. SOURCE HANDLING ---
    is_image = False
    video_cap = None
    
    # Check for image file extensions
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    if str(source).lower().endswith(image_extensions):
        is_image = True
        frame = cv2.imread(source)
        if frame is None:
            print(f"Error: Could not read image '{source}'")
            return
    else:
        # Webcam or Video
        if str(source).isdigit():
            source = int(source)
        
        # Optimize backend for video (CAP_DSHOW for Windows, CAP_V4L2 for Linux)
        if sys.platform == 'win32' and isinstance(source, int):
             video_cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        else:
             video_cap = cv2.VideoCapture(source)

        if not video_cap.isOpened():
            print(f"Error: Could not open source '{source}'.")
            return
            
        # Optional: Force camera to lower res if supported (reduces USB bandwidth)
        if isinstance(source, int):
            video_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            video_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
        print("Stream started. Press 'q' to exit.")

    # --- 3. OPTIMIZED LOOP ---
    try:
        # Pre-calculate resize dimensions if needed to save CPU cycles
        target_height = 480
        
        while True:
            if not is_image:
                ret, frame = video_cap.read()
                if not ret:
                    break
            
            # --- FAST RESIZE ---
            # Only resize if the image is actually massive to save CPU time
            h, w = frame.shape[:2]
            if h > target_height:
                scale = target_height / h
                new_w = int(w * scale)
                # usage of INTER_NEAREST is faster than LINEAR, slightly less quality but faster
                frame = cv2.resize(frame, (new_w, target_height), interpolation=cv2.INTER_NEAREST)

            # --- INFERENCE ---
            # half=True: Uses FP16 (Massive Speedup on NVIDIA)
            # imgsz=480: Tells YOLO the input size explicitly
            # vid_stride=1: Process every frame (set to 2 or 3 to skip frames for speed)
            results = model.predict(
                frame, 
                conf=0.5, 
                device=device, 
                half=(device=='cuda'),  # ENABLE HALF PRECISION
                imgsz=target_height,    # Optimize internal tensor size
                verbose=False,
                max_det=50              # Limit max detections to speed up post-process
            )
            
            result = results[0]

            # --- VISUALIZATION ---
            # result.plot() is convenient but can be slow. 
            # We use it here, but ensure we aren't rendering massive text.
            annotated_frame = result.plot(line_width=2, font_size=1)

            # Total Count
            total_trolleys = len(result.boxes)
            
            # Draw overlay
            cv2.rectangle(annotated_frame, (0, 0), (220, 35), (0, 0, 0), -1)
            cv2.putText(annotated_frame, f"Count: {total_trolleys}", (10, 25), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Show
            cv2.imshow("High Performance YOLO", annotated_frame)

            if is_image:
                cv2.waitKey(0)
                break
            else:
                # 1ms delay is enough
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    except KeyboardInterrupt:
        print("Stopping...")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        if video_cap:
            video_cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    # Get source from command line or default to 0
    src = sys.argv[1] if len(sys.argv) > 1 else "0"
    run_inference(src)