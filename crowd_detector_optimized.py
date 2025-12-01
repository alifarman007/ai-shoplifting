"""
Crowd Detection System with Heat Mapping
Detects crowd density and triggers alerts based on person count
Optimized for RTX 2050 GPU and 4K RTSP streams
"""

import cv2
import numpy as np
from ultralytics import YOLO
import argparse
import time
from collections import deque
from datetime import datetime
import threading
from queue import Queue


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
            
            # Try to set RTSP transport to TCP (more reliable)
            # Note: This may need to be set via environment variable or ffmpeg options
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
        if self.thread is not None:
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


class CrowdDetector:
    def __init__(self, device='cuda', alert_threshold=5, warning_threshold=2, 
                 process_width=960, process_height=540):
        """
        Initialize the crowd detection system
        
        Args:
            device: 'cuda' or 'cpu'
            alert_threshold: Number of people to trigger critical alert
            warning_threshold: Number of people to trigger warning
            process_width: Width for processing (smaller = faster)
            process_height: Height for processing (smaller = faster)
        """
        self.device = device
        self.alert_threshold = alert_threshold
        self.warning_threshold = warning_threshold
        self.process_width = process_width
        self.process_height = process_height
        
        # Load YOLO model for person detection
        print("[INFO] Loading YOLOv11 model for person detection...")
        self.model = YOLO("yolo11m.pt")
        
        # Warm up the model
        print("[INFO] Warming up model...")
        dummy = np.zeros((self.process_height, self.process_width, 3), dtype=np.uint8)
        self.model.predict(dummy, device=self.device, verbose=False)
        print("[INFO] Model ready!")
        
        # Tracking data
        self.person_count_history = deque(maxlen=30)  # Last 30 frames
        self.max_count_today = 0
        self.alert_cooldown = 3.0  # Seconds between alerts
        self.last_alert_time = 0
        self.last_warning_time = 0
        
        # Heat map settings - pre-allocate at processing resolution
        self.heat_map = np.zeros((process_height, process_width), dtype=np.float32)
        self.heat_decay = 0.95  # Heat map decay rate
        self.heat_intensity = 50  # Heat intensity per person
        
        # Pre-compute gaussian kernel for heat map (faster than per-frame calculation)
        self.gaussian_kernel_size = 101  # Must be odd
        self.gaussian_kernel = self._create_gaussian_kernel(self.gaussian_kernel_size)
        
        # Statistics
        self.total_frames = 0
        self.crowd_events = []
        
        # Scale factors (will be set when first frame arrives)
        self.scale_x = 1.0
        self.scale_y = 1.0
        
        # FPS tracking
        self.fps_history = deque(maxlen=30)
        self.last_time = time.time()
        
    def _create_gaussian_kernel(self, size):
        """Pre-compute a gaussian kernel for heat map generation"""
        x = np.arange(size) - size // 2
        kernel_1d = np.exp(-x**2 / (2 * (size // 4)**2))
        kernel_2d = np.outer(kernel_1d, kernel_1d)
        return (kernel_2d / kernel_2d.max() * self.heat_intensity).astype(np.float32)
    
    def detect_persons(self, frame):
        """
        Detect all persons in the frame (already resized)
        Returns: list of bounding boxes and count
        """
        results = self.model.predict(
            frame, 
            device=self.device, 
            verbose=False, 
            conf=0.5,
            classes=[0]  # Only detect person class - faster
        )
        
        person_boxes = []
        person_count = 0
        
        for result in results:
            if result.boxes is None:
                continue
            
            boxes = result.boxes
            for box in boxes:
                person_count += 1
                bbox = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                person_boxes.append({
                    'bbox': bbox,
                    'confidence': conf
                })
        
        return person_boxes, person_count
    
    def update_heat_map(self, person_boxes):
        """
        Update heat map based on person locations (optimized version)
        """
        # Decay existing heat
        self.heat_map *= self.heat_decay
        
        # Add heat at person locations using pre-computed kernel
        half_size = self.gaussian_kernel_size // 2
        h, w = self.heat_map.shape
        
        for person in person_boxes:
            bbox = person['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            
            # Person center
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            # Calculate the region to update
            y_start = max(0, center_y - half_size)
            y_end = min(h, center_y + half_size + 1)
            x_start = max(0, center_x - half_size)
            x_end = min(w, center_x + half_size + 1)
            
            # Calculate kernel region
            ky_start = half_size - (center_y - y_start)
            ky_end = half_size + (y_end - center_y)
            kx_start = half_size - (center_x - x_start)
            kx_end = half_size + (x_end - center_x)
            
            # Add heat
            self.heat_map[y_start:y_end, x_start:x_end] += \
                self.gaussian_kernel[ky_start:ky_end, kx_start:kx_end]
        
        # Clip heat map values
        np.clip(self.heat_map, 0, 255, out=self.heat_map)
        
        return self.heat_map
    
    def create_heat_overlay(self, frame, heat_map):
        """
        Create heat map overlay on frame (optimized)
        """
        # Resize heat map to match frame if needed
        if heat_map.shape[:2] != frame.shape[:2]:
            heat_map = cv2.resize(heat_map, (frame.shape[1], frame.shape[0]))
        
        # Normalize and convert in one step
        heat_normalized = np.clip(heat_map, 0, 255).astype(np.uint8)
        
        # Apply colormap (hot colors)
        heat_colored = cv2.applyColorMap(heat_normalized, cv2.COLORMAP_JET)
        
        # Blend with original frame
        cv2.addWeighted(frame, 0.6, heat_colored, 0.4, 0, dst=frame)
        
        return frame
    
    def get_crowd_status(self, count):
        """
        Determine crowd status based on count
        """
        if count >= self.alert_threshold:
            return "CRITICAL", (0, 0, 255)  # Red
        elif count >= self.warning_threshold:
            return "WARNING", (0, 165, 255)  # Orange
        else:
            return "NORMAL", (0, 255, 0)  # Green
    
    def draw_statistics(self, frame, person_count, fps):
        """
        Draw statistics and alerts on frame
        """
        h, w = frame.shape[:2]
        
        # Get crowd status
        status, color = self.get_crowd_status(person_count)
        
        # Create status panel
        panel_height = 120
        panel = np.zeros((panel_height, w, 3), dtype=np.uint8)
        panel[:] = (40, 40, 40)  # Dark gray background
        
        # Draw status
        status_text = f"STATUS: {status}"
        cv2.putText(panel, status_text, (15, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        
        # Draw person count
        count_text = f"PEOPLE: {person_count}"
        cv2.putText(panel, count_text, (15, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Draw FPS
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(panel, fps_text, (w - 150, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Draw threshold info
        threshold_text = f"Warn: {self.warning_threshold} | Alert: {self.alert_threshold}"
        cv2.putText(panel, threshold_text, (15, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Draw max count today
        max_text = f"Peak: {self.max_count_today}"
        cv2.putText(panel, max_text, (w - 150, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        
        # Combine panel with frame
        combined = np.vstack([panel, frame])
        
        # Draw alert banner if needed
        if status == "CRITICAL":
            banner_h = 50
            cv2.rectangle(combined, (0, panel_height), (w, panel_height + banner_h), 
                         (0, 0, 255), -1)
            cv2.putText(combined, "!!! CROWD ALERT - HIGH DENSITY !!!", 
                       (w//2 - 200, panel_height + 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        elif status == "WARNING":
            banner_h = 40
            cv2.rectangle(combined, (0, panel_height), (w, panel_height + banner_h), 
                         (0, 165, 255), -1)
            cv2.putText(combined, "CROWD GROWING - MONITORING", 
                       (w//2 - 180, panel_height + 28), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return combined
    
    def draw_person_boxes(self, frame, person_boxes, person_count):
        """
        Draw bounding boxes around detected persons
        """
        status, color = self.get_crowd_status(person_count)
        
        for idx, person in enumerate(person_boxes):
            bbox = person['bbox']
            
            x1, y1, x2, y2 = map(int, bbox)
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw person number
            label = f"P{idx + 1}"
            cv2.putText(frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return frame
    
    def process_frame(self, frame, show_heat_map=True):
        """
        Process a single frame and detect crowd
        """
        self.total_frames += 1
        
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
            process_frame = frame
            self.scale_x = 1.0
            self.scale_y = 1.0
        
        # Detect persons on resized frame
        person_boxes, person_count = self.detect_persons(process_frame)
        
        # Update statistics
        self.person_count_history.append(person_count)
        self.max_count_today = max(self.max_count_today, person_count)
        
        # Update heat map (at processing resolution)
        heat_map = self.update_heat_map(person_boxes)
        
        # For display, we work at a reasonable display size
        # Scale boxes back to process_frame coordinates for drawing
        # (We'll draw on process_frame which is already a good display size)
        
        # Create visualization on the smaller frame
        if show_heat_map:
            process_frame = self.create_heat_overlay(process_frame, heat_map)
        
        # Draw person boxes
        process_frame = self.draw_person_boxes(process_frame, person_boxes, person_count)
        
        # Draw statistics panel
        display_frame = self.draw_statistics(process_frame, person_count, current_fps)
        
        # Check for alerts
        alerts = []
        status, _ = self.get_crowd_status(person_count)
        
        # Critical alert
        if status == "CRITICAL" and current_time - self.last_alert_time > self.alert_cooldown:
            self.last_alert_time = current_time
            alerts.append({
                'type': 'CRITICAL',
                'count': person_count,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
            
            # Log event
            self.crowd_events.append({
                'type': 'CRITICAL',
                'count': person_count,
                'frame': self.total_frames,
                'time': datetime.now()
            })
        
        # Warning
        elif status == "WARNING" and current_time - self.last_warning_time > self.alert_cooldown:
            self.last_warning_time = current_time
            alerts.append({
                'type': 'WARNING',
                'count': person_count,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
        
        return display_frame, person_count, alerts
    
    def get_average_count(self):
        """
        Get average person count from recent frames
        """
        if len(self.person_count_history) == 0:
            return 0
        return sum(self.person_count_history) / len(self.person_count_history)
    
    def get_statistics(self):
        """
        Get detection statistics
        """
        return {
            'total_frames': self.total_frames,
            'max_count_today': self.max_count_today,
            'average_count': self.get_average_count(),
            'critical_events': len([e for e in self.crowd_events if e['type'] == 'CRITICAL']),
            'warning_events': len([e for e in self.crowd_events if e['type'] == 'WARNING'])
        }


def main():
    parser = argparse.ArgumentParser(description="Crowd Detection System (Optimized for 4K RTSP)")
    parser.add_argument("--source", type=str, default="0", 
                       help="Video source: 0 for webcam, path to video, or RTSP URL")
    parser.add_argument("--device", type=str, default="cuda", 
                       help="Device to run inference: 'cuda' or 'cpu'")
    parser.add_argument("--alert", type=int, default=5, 
                       help="Person count for critical alert (default: 5)")
    parser.add_argument("--warning", type=int, default=2, 
                       help="Person count for warning (default: 2)")
    parser.add_argument("--output", type=str, default=None, 
                       help="Path to save output video (optional)")
    parser.add_argument("--no-heatmap", action="store_true", 
                       help="Disable heat map visualization")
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
    
    args = parser.parse_args()
    
    # Initialize detector
    print(f"[INFO] Initializing optimized crowd detector...")
    print(f"[INFO] Processing resolution: {args.process_width}x{args.process_height}")
    print(f"[INFO] Warning threshold: {args.warning} people")
    print(f"[INFO] Alert threshold: {args.alert} people")
    
    detector = CrowdDetector(
        device=args.device,
        alert_threshold=args.alert,
        warning_threshold=args.warning,
        process_width=args.process_width,
        process_height=args.process_height
    )
    
    # Open video source with optimized capture for RTSP
    print(f"[INFO] Opening video source: {args.source}")
    
    is_rtsp = isinstance(args.source, str) and args.source.startswith('rtsp')
    
    if args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
    elif is_rtsp:
        # Use threaded capture for RTSP to avoid buffering lag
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
    print("[INFO] Press 'q' to quit, 's' to save screenshot, 'r' to reset statistics")
    
    # Setup video writer if output specified
    out = None
    if args.output:
        output_height = args.process_height + 120 + 50  # Frame + panel + possible banner
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(args.output, fourcc, fps, (args.process_width, output_height))
        print(f"[INFO] Recording to: {args.output}")
    
    frame_count = 0
    process_count = 0
    start_time = time.time()
    
    # Calculate display scale to fit window
    display_width = args.display_width
    display_scale = display_width / args.process_width
    display_height = int((args.process_height + 120 + 50) * display_scale)  # Include panel
    
    print(f"[INFO] Display window: {display_width}x{display_height}")
    
    # Create named window with resize capability
    if args.display or args.source == "0":
        cv2.namedWindow("Crowd Detection System", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Crowd Detection System", display_width, display_height)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                if is_rtsp:
                    # For RTSP, just skip bad frames
                    continue
                break
            
            frame_count += 1
            
            # Skip frames if configured (for even faster processing)
            if args.skip_frames > 0 and frame_count % (args.skip_frames + 1) != 0:
                continue
            
            process_count += 1
            
            # Process frame
            show_heatmap = not args.no_heatmap
            processed_frame, person_count, alerts = detector.process_frame(
                frame, show_heat_map=show_heatmap
            )
            
            # Print alerts
            for alert in alerts:
                if alert['type'] == 'CRITICAL':
                    print(f"\n{'='*60}")
                    print(f"🚨 [CRITICAL ALERT] {alert['timestamp']}")
                    print(f"{'='*60}")
                    print(f"   CROWD ALERT: {alert['count']} people detected!")
                    print(f"   Alert threshold: {args.alert} people")
                    print(f"{'='*60}\n")
                
                elif alert['type'] == 'WARNING':
                    print(f"\n⚠️  [WARNING] {alert['timestamp']} - {alert['count']} people")
            
            # Status update every 60 processed frames
            if process_count % 60 == 0:
                elapsed = time.time() - start_time
                current_fps = process_count / elapsed
                avg_count = detector.get_average_count()
                
                print(f"[INFO] Processed: {process_count} | FPS: {current_fps:.1f} | "
                      f"Current: {person_count} | Avg: {avg_count:.1f}")
            
            # Save frame if output specified
            if out is not None:
                out.write(processed_frame)
            
            # Display frame
            if args.display or args.source == "0":
                cv2.imshow("Crowd Detection System", processed_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save screenshot
                    filename = f"crowd_screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(filename, processed_frame)
                    print(f"[INFO] Screenshot saved: {filename}")
                elif key == ord('r'):
                    # Reset statistics
                    detector.person_count_history.clear()
                    detector.max_count_today = 0
                    detector.crowd_events.clear()
                    print("[INFO] Statistics reset")
    
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    
    finally:
        # Cleanup
        cap.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()
        
        # Print final statistics
        stats = detector.get_statistics()
        total_time = time.time() - start_time
        
        print(f"\n{'='*60}")
        print("FINAL STATISTICS")
        print(f"{'='*60}")
        print(f"Total frames processed: {stats['total_frames']}")
        print(f"Processing time: {total_time:.2f}s")
        print(f"Average FPS: {stats['total_frames']/max(total_time, 0.001):.2f}")
        print(f"Peak crowd count: {stats['max_count_today']} people")
        print(f"Average crowd count: {stats['average_count']:.2f} people")
        print(f"Critical alerts: {stats['critical_events']}")
        print(f"Warnings: {stats['warning_events']}")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
