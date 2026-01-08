import cv2
from ultralytics import YOLO
import time
import os

# Load the YOLO model
model = YOLO("best (10).pt")  # Replace with your model path

# Open the webcam
cap = cv2.VideoCapture(0)  # Use 0 for the built-in webcam

# Video paths
videos = {
    "default": "D:/大三 设计/垃圾/default.mp4",  # Video to play when no object is detected 默认
    0: "D:\大三 设计\垃圾\Date_cable.mp4",  # 电池1
    1: "D:\大三 设计\垃圾\Date_cable.mp4",   #充电器1
    2: "D:\大三 设计\垃圾\Electronic.mp4",    #电子元件1
    3: "D:\大三 设计\垃圾\Glass_bottle.mp4",  #快递盒 
    4: "D:\大三 设计\垃圾\Glass_bottle.mp4",   #玻璃瓶1
    5: "D:\大三 设计\垃圾\Gloves.mp4", #手套
    6: "D:\大三 设计\垃圾\plastic_bowl.mp4",  #塑料杯1
    7: "D:\大三 设计\垃圾\Plastic_bowl.mp4",   #塑料碗
    8: "D:\大三 设计\垃圾\Tyre.mp4",   #轮胎
    9: "D:\大三 设计\垃圾\Coke_can.mp4", #可乐罐
    10: "D:\大三 设计\垃圾\plastic_bottle.mp4",   #塑料杯1
    11: "D:\大三 设计\垃圾\telephone.mp4",   #手机1
    12: "D:\大三 设计\垃圾\telephone.mp4",   #手机1
    13: "D:\大三 设计\垃圾\telephone.mp4",   #手机1
}

# Check if default video exists
if not os.path.exists(videos["default"]):
    print(f"Error: Default video '{videos['default']}' not found!")
    exit()

# Variables to track detection
current_class = None
class_start_time = None
video_cap = None  # Variable to handle video playback
is_video_playing = False  # Track if a video is currently playing
is_detection_enabled = True  # Control when to allow detection (e.g., during video playback)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Run YOLO inference on the frame only when video is not playing
    if is_detection_enabled:
        results = model(frame)
        detected_classes = [int(result.cls) for result in results[0].boxes]

        # Check if any object is detected
        if detected_classes:
            most_frequent_class = max(set(detected_classes), key=detected_classes.count)
            print(f"Detected class: {most_frequent_class}")
            
            if most_frequent_class == current_class:
                # Increment time if the same class is detected
                if class_start_time is None:
                    class_start_time = time.time()
                elif time.time() - class_start_time > 2:
                    # If the same class is detected for more than 2 seconds, switch video
                    if video_cap:
                        video_cap.release()  # Release the previous video
                    video_path = videos.get(most_frequent_class, videos["default"])
                    if not os.path.exists(video_path):
                        print(f"Error: Video file '{video_path}' not found!")
                        break
                    video_cap = cv2.VideoCapture(video_path)
                    if not video_cap.isOpened():
                        print(f"Error: Failed to open video file '{video_path}'")
                        break
                    print(f"Playing video for class {most_frequent_class}: {video_path}")
                    is_video_playing = True  # Start playing video
                    is_detection_enabled = False  # Disable detection while video is playing
                    current_class = None  # Reset to allow replaying the same video
            else:
                # Detected a different class
                current_class = most_frequent_class
                class_start_time = time.time()
        else:
            # No object detected, play default video
            if video_cap:
                video_cap.release()
            video_cap = cv2.VideoCapture(videos["default"])
            if not video_cap.isOpened():
                print(f"Error: Failed to open default video '{videos['default']}'")
                break
            is_video_playing = True  # Start playing default video
            is_detection_enabled = True  # Disable detection while video is playing
            current_class = None
            class_start_time = None

    # Play video if any
    if video_cap and video_cap.isOpened():
        ret, video_frame = video_cap.read()
        if ret:
            cv2.imshow("Video Playback", video_frame)
        else:
            print("Video ended, restarting...")
            # Restart video if it ends
            video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            # Wait until the video has finished playing
            while video_cap.isOpened():
                ret, video_frame = video_cap.read()
                if ret:
                    cv2.imshow("Video Playback", video_frame)
                    # Check if video is finished
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                else:
                    break
            # After video finishes, resume object detection
            video_cap.release()
            is_video_playing = False  # End video playback
            is_detection_enabled = True  # Enable detection after video ends
            current_class = None
            class_start_time = None

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release all resources
cap.release()
if video_cap:
    video_cap.release()
cv2.destroyAllWindows()
