#!/usr/bin/env python3
import depthai as dai  # MUST be first to prevent TLS memory allocation errors
import os
import cv2
import numpy as np
import rospy
from std_msgs.msg import String
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

# ==========================================
TARGET_GATE_COLOR = "Red" #Green

# Dynamically resolve absolute path to avoid rosrun directory issues
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_BLOB_PATH = os.path.join(SCRIPT_DIR, "models", "best_openvino_2022.1_8shave.blob")
# ==========================================

def detect_gate_color(crop_img):
    hsv = cv2.cvtColor(crop_img, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 50, 50])
    upper_green = np.array([85, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    
    lower_red1, upper_red1 = np.array([0, 70, 50]), np.array([10, 255, 255])
    lower_red2, upper_red2 = np.array([170, 70, 50]), np.array([180, 255, 255])
    mask_red = cv2.bitwise_or(cv2.inRange(hsv, lower_red1, upper_red1), 
                              cv2.inRange(hsv, lower_red2, upper_red2))
                              
    if cv2.countNonZero(mask_green) > cv2.countNonZero(mask_red) and cv2.countNonZero(mask_green) > 50:
        return "Green"
    elif cv2.countNonZero(mask_red) > cv2.countNonZero(mask_green) and cv2.countNonZero(mask_red) > 50:
        return "Red"
    return "Unknown"

def main():
    # Initialize ROS Node
    rospy.init_node('gate_vision_publisher', anonymous=True)
    
    # Publishers and Bridge
    cmd_pub = rospy.Publisher('/vision/gate_cmd', String, queue_size=1)
    image_pub = rospy.Publisher('/vision/debug_feed', Image, queue_size=1)
    bridge = CvBridge()
    
    rate = rospy.Rate(10) # 10 Hz

    # Define DepthAI Pipeline
    pipeline = dai.Pipeline()

    # 1. Camera Node
    camRgb = pipeline.create(dai.node.ColorCamera)
    camRgb.setPreviewSize(480, 480) 
    camRgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    camRgb.setInterleaved(False)
    camRgb.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
    camRgb.setFps(12)

    # 2. YOLO Detection Network Node (Running on OAK-D)
    detectionNetwork = pipeline.create(dai.node.YoloDetectionNetwork)
    
    if not os.path.exists(MODEL_BLOB_PATH):
        rospy.logerr(f"Blob file not found at: {MODEL_BLOB_PATH}")
        return
        
    detectionNetwork.setBlobPath(MODEL_BLOB_PATH)
    detectionNetwork.setConfidenceThreshold(0.2)
    detectionNetwork.setIouThreshold(0.5)
    
    # --- YOLOv5 Configuration ---
    detectionNetwork.setNumClasses(1) 
    detectionNetwork.setCoordinateSize(4)
    detectionNetwork.setAnchors([10,13, 16,30, 33,23, 30,61, 62,45, 59,119, 116,90, 156,198, 373,326])
    
    # Mask values mapped specifically for a 480x480 input resolution
    detectionNetwork.setAnchorMasks({
        "side60": [0, 1, 2],
        "side30": [3, 4, 5],
        "side15": [6, 7, 8]
    })
    
    detectionNetwork.setNumInferenceThreads(2)
    detectionNetwork.input.setBlocking(False)

    # 3. Output Links to Host
    xoutRgb = pipeline.create(dai.node.XLinkOut)
    xoutRgb.setStreamName("rgb")
    xoutNN = pipeline.create(dai.node.XLinkOut)
    xoutNN.setStreamName("nn")

    # Link nodes
    camRgb.preview.link(detectionNetwork.input)
    camRgb.preview.link(xoutRgb.input)
    detectionNetwork.out.link(xoutNN.input)

    with dai.Device(pipeline) as device:
        # Fetch queues from device
        qRgb = device.getOutputQueue(name="rgb", maxSize=4, blocking=False)
        qDet = device.getOutputQueue(name="nn", maxSize=4, blocking=False)
        
        rospy.loginfo(f"Vision Node Started. Targeting {TARGET_GATE_COLOR} Gate. Publishing video to /vision/debug_feed")
        
        while not rospy.is_shutdown():
            # Change tryGet() to get()
            inRgb = qRgb.get() 
            inDet = qDet.get()
            
            # Add a debug print so we KNOW the loop is turning
            #rospy.loginfo_throttle(1, "Successfully grabbed a frame from OAK-D!")
            
            # (Remove the 'if inRgb is None' check since get() ensures we have a frame)
            
            frame = inRgb.getCvFrame()
            # ... rest of your code ...
            detections = inDet.detections
            
            frame_h, frame_w = frame.shape[:2]
            cam_center_x, cam_center_y = frame_w // 2, frame_h // 2
            
            target_gate_box = None 
            command = "SEARCH" # Default fallback
            
            # Process detections
            for det in detections:
                x1 = int(det.xmin * frame_w)
                y1 = int(det.ymin * frame_h)
                x2 = int(det.xmax * frame_w)
                y2 = int(det.ymax * frame_h)
                
                # Keep within bounds
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame_w, x2), min(frame_h, y2)
                
                gate_crop = frame[y1:y2, x1:x2]
                
                if gate_crop.size > 0 and detect_gate_color(gate_crop) == TARGET_GATE_COLOR:
                    target_gate_box = (x1, y1, x2, y2)
                    break 
            
            if target_gate_box:
                x1, y1, x2, y2 = target_gate_box
                gate_center_x, gate_center_y = (x1 + x2) // 2, (y1 + y2) // 2
                gate_area = (x2 - x1) * (y2 - y1)
                
                tolerance = 40 
                target_area = (frame_w * frame_h) * 0.4 
                
                # Navigation logic
                if gate_center_y < cam_center_y - tolerance:
                    command = "HEAVE_UP"
                elif gate_center_y > cam_center_y + tolerance:
                    command = "HEAVE_DOWN"
                elif gate_center_x < cam_center_x - tolerance:
                    command = "SWAY_LEFT"
                elif gate_center_x > cam_center_x + tolerance:
                    command = "SWAY_RIGHT"
                elif gate_area < target_area:
                    command = "SURGE_FORWARD"
                else:
                    command = "PASS_THROUGH"
                    
                # Visuals
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(frame, (gate_center_x, gate_center_y), 5, (0, 0, 255), -1)

            # Draw command text
            cv2.putText(frame, f"CMD: {command}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # Publish string command
            cmd_pub.publish(command)
            
            # Convert OpenCV frame to ROS Image message and publish
            try:
                img_msg = bridge.cv2_to_imgmsg(frame, encoding="bgr8")
                image_pub.publish(img_msg)
            except Exception as e:
                rospy.logerr(f"Failed to convert image: {e}")
            
            rate.sleep()

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
