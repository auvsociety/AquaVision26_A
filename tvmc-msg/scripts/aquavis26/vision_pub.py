#!/usr/bin/env python3
import rospy
import cv2
import numpy as np
import time
import json
import sys
from pathlib import Path
from std_msgs.msg import Float32MultiArray, String
import depthai as dai # <-- Added DepthAI

# ---------------------------------------------------------
# PREPROCESSING FUNCTION (CLAHE Equalization)
# Note: This now only applies to Host-side CV logic. 
# The OAK-D runs YOLO on the raw hardware frame.
# ---------------------------------------------------------
def preprocess_frame(img):
    img = cv2.resize(img, (480, 480), interpolation=cv2.INTER_LINEAR)
    # Uncomment your CLAHE logic here if needed for CV fallback
    return img

# ---------------------------------------------------------
# NEW SIMPLE CV LOGIC (Color Check inside YOLO Box)
# ---------------------------------------------------------
def get_gate_color(frame, box):
    x1, y1, x2, y2 = map(int, box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0: return 'unknown'

    h, w, _ = roi.shape
    mask_weights = np.ones((h, w), dtype=np.uint8) * 255
    margin_x, margin_y = int(w * 0.15), int(h * 0.15)
    
    if margin_x > 0 and margin_y > 0:
        cv2.rectangle(mask_weights, (margin_x, margin_y), (w - margin_x, h - margin_y), 0, -1)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    lower_green, upper_green = np.array([40, 40, 40]), np.array([80, 255, 255])
    lower_red1, upper_red1 = np.array([0, 50, 50]), np.array([10, 255, 255])
    lower_red2, upper_red2 = np.array([170, 50, 50]), np.array([180, 255, 255])

    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    mask_red = cv2.bitwise_or(cv2.inRange(hsv, lower_red1, upper_red1), cv2.inRange(hsv, lower_red2, upper_red2))

    final_green = cv2.bitwise_and(mask_green, mask_green, mask=mask_weights)
    final_red = cv2.bitwise_and(mask_red, mask_red, mask=mask_weights)

    green_pixels, red_pixels = cv2.countNonZero(final_green), cv2.countNonZero(final_red)

    if red_pixels > (green_pixels + 50) and red_pixels > 20: return 'red'
    elif green_pixels > red_pixels and green_pixels > 20: return 'green'
    return 'unknown'

# ---------------------------------------------------------
# LEGACY CV LOGIC FUNCTIONS
# ---------------------------------------------------------
TARGET_COLOR = "red"   
MIN_THICKNESS = 4      
EDGE_TOLERANCE = 2     
CONNECT_DIST = 300     
THICKNESS_DROP_RATIO = 0.5 

def white_balance(img):
    result = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    avg_a = np.average(result[:, :, 1])
    avg_b = np.average(result[:, :, 2])
    result = result.astype(np.float32)
    result[:, :, 1] = result[:, :, 1] - ((avg_a - 128) * (result[:, :, 0] / 255.0) * 1.1)
    result[:, :, 2] = result[:, :, 2] - ((avg_b - 128) * (result[:, :, 0] / 255.0) * 1.1)
    result = np.clip(result, 0, 255).astype(np.uint8)
    result = cv2.cvtColor(result, cv2.COLOR_LAB2BGR)
    return result

def get_color_mask(hsv, color):
    if color == "red":
        lower_red1 = np.array([0, 120, 70]); upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 120, 70]); upper_red2 = np.array([180, 255, 255])
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        return cv2.bitwise_or(mask1, mask2)
    elif color == "green":
        lower_green = np.array([40, 70, 70]); upper_green = np.array([90, 255, 255])
        return cv2.inRange(hsv, lower_green, upper_green)
    return None

def classify_poles(contours, frame_w, frame_h):
    vertical_poles = []
    horizontal_poles = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < MIN_THICKNESS and h < MIN_THICKNESS: continue
        
        is_vertical = h > 1.2 * w
        is_horizontal = w > 1.2 * h
        
        pole = {'rect': (x, y, w, h), 'center': (x + w//2, y + h//2), 
                'thickness': 0, 'is_edge': False, 'color': (0, 255, 255)} 

        if is_vertical:
            pole['thickness'] = w
            if y < EDGE_TOLERANCE and (y + h) > (frame_h - EDGE_TOLERANCE):
                pole['is_edge'] = True
                pole['color'] = (0, 0, 255) 
            vertical_poles.append(pole)
        elif is_horizontal:
            pole['thickness'] = h
            if x < EDGE_TOLERANCE and (x + w) > (frame_w - EDGE_TOLERANCE):
                pole['is_edge'] = True
                pole['color'] = (0, 0, 255)
            horizontal_poles.append(pole)
    return vertical_poles, horizontal_poles

def sort_and_filter_logic(poles):
    if not poles: return []
    poles.sort(key=lambda p: (p['is_edge'], p['thickness']), reverse=True)
    top_poles = poles[:2]
    if len(top_poles) == 2:
        if top_poles[1]['thickness'] < (top_poles[0]['thickness'] * THICKNESS_DROP_RATIO):
            return [top_poles[0]]
    return top_poles

def detect_corners(v_poles, h_poles):
    corners = []
    for v in v_poles:
        vx, vy, vw, vh = v['rect']
        v_cx, v_cy = v['center']
        for h in h_poles:
            hx, hy, hw, hh = h['rect']
            h_cx, h_cy = h['center']
            dx = max(0, vx - (hx + hw), hx - (vx + vw))
            dy = max(0, vy - (hy + hh), hy - (vy + vh))
            if dx < CONNECT_DIST and dy < CONNECT_DIST:
                is_top = h_cy < v_cy; is_left = v_cx < h_cx 
                if is_top and is_left: ctype = "Top-Left"
                elif is_top and not is_left: ctype = "Top-Right"
                elif not is_top and is_left: ctype = "Bottom-Left"
                else: ctype = "Bottom-Right"
                corners.append({'pt': (int((v_cx + h_cx)/2), int((v_cy + h_cy)/2)), 'type': ctype})
    return corners

# ---------------------------------------------------------
# OAK-D PIPELINE SETUP
# ---------------------------------------------------------
def create_pipeline(blob_path):
    pipeline = dai.Pipeline()

    # Define sources and outputs
    camRgb = pipeline.create(dai.node.ColorCamera)
    detectionNetwork = pipeline.create(dai.node.YoloDetectionNetwork)
    xoutRgb = pipeline.create(dai.node.XLinkOut)
    xoutNN = pipeline.create(dai.node.XLinkOut)

    xoutRgb.setStreamName("rgb")
    xoutNN.setStreamName("nn")

    # Camera Properties (480x480)
    camRgb.setPreviewSize(480, 480)
    camRgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    camRgb.setInterleaved(False)
    camRgb.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
    camRgb.setFps(30)

    # Network settings
    detectionNetwork.setConfidenceThreshold(0.2)
    detectionNetwork.setNumClasses(1)  # Modify if your model has > 1 class
    detectionNetwork.setCoordinateSize(4)
    
    # IMPORTANT: Update these anchors to match your specific YOLOv5 training config.
    # These are standard YOLOv5 defaults.
    detectionNetwork.setAnchors([10,13, 16,30, 33,23, 30,61, 62,45, 59,119, 116,90, 156,198, 373,326])
    detectionNetwork.setAnchorMasks({"side15": [0,1,2], "side30": [3,4,5], "side60": [6,7,8]}) 
    
    detectionNetwork.setIouThreshold(0.5)
    detectionNetwork.setBlobPath(blob_path)
    detectionNetwork.setNumInferenceThreads(2)
    detectionNetwork.input.setBlocking(False)

    # Linking
    camRgb.preview.link(detectionNetwork.input)
    camRgb.preview.link(xoutRgb.input) # Send frames to Host for CV Logic
    detectionNetwork.out.link(xoutNN.input)

    return pipeline

# ---------------------------------------------------------
# MAIN PUBLISHER
# ---------------------------------------------------------
def main():
    rospy.init_node('hybrid_publisher', anonymous=True)
    
    # FLAGS SETUP
    no_show_viz = '--noviz' in sys.argv or rospy.get_param('~noviz', False)
    flag_nocv = '--nocv' in sys.argv or rospy.get_param('~nocv', False)
    flag_simplecv = '--simplecv' in sys.argv or rospy.get_param('~simplecv', False)
    
    if flag_nocv:
        run_legacy_cv = False
        run_simplecv = False
    elif flag_simplecv:
        run_legacy_cv = False
        run_simplecv = True
    else:
        run_legacy_cv = True
        run_simplecv = False

    rospy.loginfo("Hybrid Publisher Started (OAK-D Version).")
    rospy.loginfo(f"Visualization : {'OFF' if no_show_viz else 'ON'}")
    rospy.loginfo(f"Legacy CV Logic : {'ON' if run_legacy_cv else 'OFF'}")
    rospy.loginfo(f"Simple CV Logic : {'ON' if run_simplecv else 'OFF'}")

    # Publishers
    pub_yolo = rospy.Publisher('/yolo_detections', Float32MultiArray, queue_size=1)
    pub_hybrid_results = rospy.Publisher('/hybrid_results', String, queue_size=1)

    # Load Model Path
    blob_path = "./models/yolov5n-2.blob"
    if not Path(blob_path).exists():
        rospy.logerr(f"Blob file not found at: {blob_path}")
        return

    pipeline = create_pipeline(blob_path)

    # Connect to device and start pipeline
    with dai.Device(pipeline) as device:
        qRgb = device.getOutputQueue(name="rgb", maxSize=4, blocking=False)
        qDet = device.getOutputQueue(name="nn", maxSize=4, blocking=False)

        prev_time = time.time()
        latest_detections = []

        while not rospy.is_shutdown():
            # 1. Fetch from OAK-D (Block on RGB to maintain exact FPS pacing)
            inRgb = qRgb.get()
            inDet = qDet.tryGet()

            if inRgb is None:
                continue

            frame = inRgb.getCvFrame() # 480x480 BGR frame
            
            # Update detections if NN produced a new output, otherwise use previous
            if inDet is not None:
                latest_detections = inDet.detections

            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
            prev_time = curr_time

            # Preprocess frame (Only impacts Host-side CV logic now)
            frame = preprocess_frame(frame)
            
            # 2. Parse YOLO Inference from OAK-D
            det_data = []
            parsed_yolo_detections = []
            yolo_count = len(latest_detections)
            
            for det in latest_detections:
                # OAK-D outputs relative coordinates [0, 1]. Map back to 480x480.
                x1 = int(det.xmin * 480)
                y1 = int(det.ymin * 480)
                x2 = int(det.xmax * 480)
                y2 = int(det.ymax * 480)
                conf = det.confidence
                cls = det.label

                det_data.extend([x1, y1, x2, y2, conf, cls])
                
                gate_color = "unknown"
                if run_simplecv:
                    gate_color = get_gate_color(frame, [x1, y1, x2, y2])
                
                parsed_yolo_detections.append({
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "conf": float(conf),
                    "class": int(cls),
                    "color": gate_color
                })
                
            det_msg = Float32MultiArray(data=det_data)
            pub_yolo.publish(det_msg)

            # 3. CV Pipeline (Conditional)
            final_v, final_h, corners = [], [], []
            if run_legacy_cv:
                wb_frame = white_balance(frame)
                hsv = cv2.cvtColor(wb_frame, cv2.COLOR_BGR2HSV)
                mask = get_color_mask(hsv, TARGET_COLOR)
                
                kernel_open = np.ones((5,5), np.uint8)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
                mask = cv2.erode(mask, np.ones((3,3), np.uint8), iterations=3) 

                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                v_raw, h_raw = classify_poles(contours, 480, 480)
                
                final_v = sort_and_filter_logic(v_raw)
                final_h = sort_and_filter_logic(h_raw)

                if len(final_v) > 0 and final_v[0]['is_edge']: final_h = []
                elif len(final_h) > 0 and final_h[0]['is_edge']: final_v = []
                
                corners = detect_corners(final_v, final_h)

            # 4. Decide Active Source
            if run_legacy_cv and (len(final_v) > 0 or len(final_h) > 0):
                active_source = "LEGACY_CV"
            elif yolo_count > 0:
                active_source = "YOLO"
            else:
                active_source = "SEARCH"

            # 5. Publish Final JSON Results
            results_dict = {
                "active_source": active_source,
                "yolo_detections": parsed_yolo_detections,
                "cv_v_poles": len(final_v),
                "cv_h_poles": len(final_h),
                "corners": [c['type'] for c in corners]
            }
            pub_hybrid_results.publish(json.dumps(results_dict))
            
            # Terminal Output Formatting
            yolo_status = f"YES({yolo_count})" if yolo_count > 0 else "NO"
            if run_legacy_cv:
                cv_info = f"V={len(final_v)} H={len(final_h)} C={[c['type'] for c in corners]}"
            elif run_simplecv:
                cv_info = "SIMPLE_CV_ONLY"
            else:
                cv_info = "OFF"
                
            print(f"\rFPS: {fps:.1f} | Legacy CV: {cv_info} | YOLO: {yolo_status} | ACT: {active_source}      ", end="", flush=True)

            # 6. Optional Visualization
            if not no_show_viz:
                display_frame = frame.copy()
                
                if active_source == "LEGACY_CV":
                    for p in final_v + final_h:
                        x, y, w, h = p['rect']
                        cv2.rectangle(display_frame, (x, y), (x + w, y + h), p['color'], 2)
                    for c in corners:
                        cx, cy = c['pt']
                        cv2.circle(display_frame, (cx, cy), 10, (255, 0, 255), -1)
                
                elif active_source == "YOLO":
                    for det in parsed_yolo_detections:
                        x1, y1, x2, y2 = map(int, det["bbox"])
                        conf = det["conf"]
                        color_tag = det["color"]
                        
                        if run_simplecv:
                            if color_tag == "red": box_color = (0, 0, 255)
                            elif color_tag == "green": box_color = (0, 255, 0)
                            else: box_color = (255, 0, 0)
                            label = f"AI:{conf:.2f} [{color_tag}]"
                        else:
                            box_color = (255, 0, 0)
                            label = f"AI:{conf:.2f}"
                        
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), box_color, 2)
                        cv2.putText(display_frame, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)
                
                cv2.putText(display_frame, f"ACT: {active_source} | FPS: {fps:.1f}", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                cv2.imshow("Hybrid Publisher Output", display_frame)
                cv2.waitKey(1)

if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        pass
