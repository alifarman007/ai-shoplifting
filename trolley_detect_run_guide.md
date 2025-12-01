Source Type,Command,Notes
Video File,
python trolley_detect.py path/to/your/footage.mp4,Replace path/to/your/footage.mp4 with the actual path.
Image File,
python trolley_detect.py path/to/your/image.jpg,The script handles this as a single frame and waits for a key press.
Webcam (Index 0),
python trolley_detect.py 0,Use 1 for an external USB camera.
IP Cam (RTSP),
python trolley_detect.py ""rtsp://user:pass@192.168.1.10:554/stream""",Remember to enclose the URL in double quotes.