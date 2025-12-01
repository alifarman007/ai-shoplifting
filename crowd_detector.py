"""
Crowd Detection System with Heat Mapping
Detects crowd density and triggers alerts based on person count
Optimized for RTX 2050 GPU
"""

import cv2
import numpy as np
from ultralytics import YOLO
import argparse
import time
from collections import deque
from datetime import datetime

class CrowdDetector:
    def __init__(self, device='cuda', alert_threshold=5, warning_threshold=2):
        """
        Initialize the crowd detection system
        
        Args:
            device: 'cuda' or 'cpu'
            alert_threshold: Number of people to trigger critical alert
            warning_threshold: Number of people to trigger warning
        """
        self.device = device
        self.alert_threshold = alert_threshold
        self.warning_threshold = warning_threshold
        
        # Load YOLO model for person detection
        print("[INFO] Loading YOLOv11 model for person detection...")
        self.model = YOLO("yolo11m.pt")
        
        # Tracking data
        self.person_count_history = deque(maxlen=30)  # Last 30 frames
        self.max_count_today = 0
        self.alert_cooldown = 3.0  # Seconds between alerts
        self.last_alert_time = 0
        self.last_warning_time = 0
        
        # Heat map settings
        self.heat_map = None
        self.heat_decay = 0.95  # Heat map decay rate
        self.heat_intensity = 50  # Heat intensity per person
        
        # Statistics
        self.total_frames = 0
        self.crowd_events = []
        
    def detect_persons(self, frame):
        """
        Detect all persons in the frame
        Returns: list of bounding boxes and count
        """
        results = self.model.predict(frame, device=self.device, verbose=False, conf=0.5)
        
        person_boxes = []
        person_count = 0
        
        for result in results:
            if result.boxes is None:
                continue
            
            boxes = result.boxes
            for box in boxes:
                class_id = int(box.cls[0])
                
                # Class 0 is 'person' in COCO dataset
                if class_id == 0:
                    person_count += 1
                    bbox = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    person_boxes.append({
                        'bbox': bbox,
                        'confidence': conf
                    })
        
        return person_boxes, person_count
    
    def update_heat_map(self, frame, person_boxes):
        """
        Update heat map based on person locations
        """
        h, w = frame.shape[:2]
        
        # Initialize heat map if not exists
        if self.heat_map is None or self.heat_map.shape[:2] != (h, w):
            self.heat_map = np.zeros((h, w), dtype=np.float32)
        
        # Decay existing heat
        self.heat_map *= self.heat_decay
        
        # Add heat at person locations
        for person in person_boxes:
            bbox = person['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            
            # Create heat at person center
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            # Create gaussian heat around person
            radius = max((x2 - x1), (y2 - y1)) // 2
            
            y_coords, x_coords = np.ogrid[:h, :w]
            distance = np.sqrt((x_coords - center_x)**2 + (y_coords - center_y)**2)
            
            # Gaussian heat distribution
            heat = self.heat_intensity * np.exp(-(distance**2) / (2 * (radius**2)))
            self.heat_map += heat
        
        # Clip heat map values
        self.heat_map = np.clip(self.heat_map, 0, 255)
        
        return self.heat_map
    
    def create_heat_overlay(self, frame, heat_map):
        """
        Create heat map overlay on frame
        """
        # Normalize heat map
        heat_normalized = cv2.normalize(heat_map, None, 0, 255, cv2.NORM_MINMAX)
        heat_normalized = heat_normalized.astype(np.uint8)
        
        # Apply colormap (hot colors)
        heat_colored = cv2.applyColorMap(heat_normalized, cv2.COLORMAP_JET)
        
        # Blend with original frame
        overlay = cv2.addWeighted(frame, 0.6, heat_colored, 0.4, 0)
        
        return overlay
    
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
    
    def draw_statistics(self, frame, person_count):
        """
        Draw statistics and alerts on frame
        """
        h, w = frame.shape[:2]
        
        # Get crowd status
        status, color = self.get_crowd_status(person_count)
        
        # Create status panel
        panel_height = 150
        panel = np.zeros((panel_height, w, 3), dtype=np.uint8)
        panel[:] = (40, 40, 40)  # Dark gray background
        
        # Draw status
        status_text = f"STATUS: {status}"
        cv2.putText(panel, status_text, (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        
        # Draw person count
        count_text = f"PEOPLE COUNT: {person_count}"
        cv2.putText(panel, count_text, (20, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        # Draw threshold info
        threshold_text = f"Warning: {self.warning_threshold}  |  Alert: {self.alert_threshold}"
        cv2.putText(panel, threshold_text, (20, 115), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        
        # Draw max count today
        max_text = f"Today's Peak: {self.max_count_today}"
        cv2.putText(panel, max_text, (w - 300, 115), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        
        # Combine panel with frame
        combined = np.vstack([panel, frame])
        
        # Draw alert banner if needed
        if status == "CRITICAL":
            cv2.rectangle(combined, (0, panel_height), (w, panel_height + 80), 
                         (0, 0, 255), -1)
            cv2.putText(combined, "!!! CROWD ALERT - HIGH DENSITY !!!", 
                       (w//2 - 300, panel_height + 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        
        elif status == "WARNING":
            cv2.rectangle(combined, (0, panel_height), (w, panel_height + 60), 
                         (0, 165, 255), -1)
            cv2.putText(combined, "CROWD GROWING - MONITORING", 
                       (w//2 - 250, panel_height + 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        return combined
    
    def draw_person_boxes(self, frame, person_boxes, person_count):
        """
        Draw bounding boxes around detected persons
        """
        status, color = self.get_crowd_status(person_count)
        
        for idx, person in enumerate(person_boxes):
            bbox = person['bbox']
            conf = person['confidence']
            
            x1, y1, x2, y2 = map(int, bbox)
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw person number
            label = f"P{idx + 1}"
            cv2.putText(frame, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw center point
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            cv2.circle(frame, (center_x, center_y), 5, color, -1)
        
        return frame
    
    def process_frame(self, frame, show_heat_map=True):
        """
        Process a single frame and detect crowd
        """
        self.total_frames += 1
        
        # Detect persons
        person_boxes, person_count = self.detect_persons(frame)
        
        # Update statistics
        self.person_count_history.append(person_count)
        self.max_count_today = max(self.max_count_today, person_count)
        
        # Update heat map
        heat_map = self.update_heat_map(frame, person_boxes)
        
        # Create visualization
        if show_heat_map:
            frame = self.create_heat_overlay(frame, heat_map)
        
        # Draw person boxes
        frame = self.draw_person_boxes(frame, person_boxes, person_count)
        
        # Draw statistics panel
        frame = self.draw_statistics(frame, person_count)
        
        # Check for alerts
        alerts = []
        current_time = time.time()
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
        
        return frame, person_count, alerts
    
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
    parser = argparse.ArgumentParser(description="Crowd Detection System")
    parser.add_argument("--source", type=str, default="0", 
                       help="Video source: 0 for webcam, or path to video file")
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
    
    args = parser.parse_args()
    
    # Initialize detector
    print(f"[INFO] Initializing crowd detector...")
    print(f"[INFO] Warning threshold: {args.warning} people")
    print(f"[INFO] Alert threshold: {args.alert} people")
    
    detector = CrowdDetector(
        device=args.device,
        alert_threshold=args.alert,
        warning_threshold=args.warning
    )
    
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
    print("[INFO] Press 'q' to quit, 's' to save screenshot, 'r' to reset statistics")
    
    # Setup video writer if output specified
    out = None
    if args.output:
        # Account for statistics panel (150px) and possible alert banner (80px)
        output_height = height + 150 + 80
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(args.output, fourcc, fps, (width, output_height))
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process frame
            show_heatmap = not args.no_heatmap
            processed_frame, person_count, alerts = detector.process_frame(
                frame, show_heat_map=show_heatmap
            )
            
            # Print alerts
            for alert in alerts:
                if alert['type'] == 'CRITICAL':
                    print(f"\n{'='*70}")
                    print(f"🚨 [CRITICAL ALERT] {alert['timestamp']}")
                    print(f"{'='*70}")
                    print(f"   CROWD ALERT: {alert['count']} people detected!")
                    print(f"   Alert threshold: {args.alert} people")
                    print(f"   Action required: Monitor crowd density")
                    print(f"{'='*70}\n")
                
                elif alert['type'] == 'WARNING':
                    print(f"\n{'='*70}")
                    print(f"⚠️  [WARNING] {alert['timestamp']}")
                    print(f"{'='*70}")
                    print(f"   Crowd growing: {alert['count']} people detected")
                    print(f"   Warning threshold: {args.warning} people")
                    print(f"{'='*70}\n")
            
            # Calculate and display FPS
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                current_fps = frame_count / elapsed
                avg_count = detector.get_average_count()
                
                print(f"[INFO] Frame {frame_count} | FPS: {current_fps:.1f} | "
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
        
        print(f"\n{'='*70}")
        print("FINAL STATISTICS")
        print(f"{'='*70}")
        print(f"Total frames processed: {stats['total_frames']}")
        print(f"Processing time: {total_time:.2f}s")
        print(f"Average FPS: {stats['total_frames']/total_time:.2f}")
        print(f"Peak crowd count: {stats['max_count_today']} people")
        print(f"Average crowd count: {stats['average_count']:.2f} people")
        print(f"Critical alerts: {stats['critical_events']}")
        print(f"Warnings: {stats['warning_events']}")
        print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
