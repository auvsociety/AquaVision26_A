#!/usr/bin/env python3
import rospy
import threading
import time
import numpy as np
import json
from statemachine import StateMachine, State
from std_msgs.msg import Float32MultiArray, Int16, Float32, String
from geometry_msgs.msg import Vector3

# Assuming these are local custom modules in your ROS workspace
try:
    from tvmc import MotionController, DoF, ControlMode
except ImportError:
    rospy.logerr("Could not import tvmc. Ensure it is in your PYTHONPATH.")

# ---------------------------------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------------------------------
TARGET_COLOR = "red"        # "red" or "green"
CONF_THRESHOLD = 0.6    #change in pub_viz.py first      
DEADZONE_X = 3          # Pixel tolerance for Sway alignment
DEADZONE_Y = 3            # Pixel tolerance for Heave alignment

YOLO_AREA_MIN_THRESHOLD = 5000           
YOLO_AREA_BLIND_SURGE_THRESHOLD = 220000

FRAME_WIDTH = 480
FRAME_HEIGHT = 480 
CENTER_X = FRAME_WIDTH // 2
CENTER_Y = FRAME_HEIGHT // 2

DATA_SOURCE = "sensors"

# PID & Targets
HEAVE_TARGET_OFFSET = -0.3
HEAVE_KP = 90.0
HEAVE_KI = -5.0
HEAVE_KD = -50.0
HEAVE_TARGET = 0.23 - HEAVE_TARGET_OFFSET     #0.95
HEAVE_ACCEPTABLE_ERROR = 0.1
HEAVE_OFFSET = 0.0

PITCH_TARGET_OFFSET = 2
PITCH_KP = 0.8 #0.8 #-0.25  #0.8
PITCH_KI = 0 #0.02
PITCH_KD = -10 #-10 # 0.15 #0.2
PITCH_TARGET = -1 - PITCH_TARGET_OFFSET
PITCH_ACCEPTABLE_ERROR = 1
PITCH_OFFSET = 0 #5

ROLL_KP = 0.8#-0.2 #0.1
ROLL_KI = 0
ROLL_KD = -10
ROLL_TARGET = 3
ROLL_ACCEPTABLE_ERROR = 1

YAW_TARGET_OFFSET = -5
YAW_KP = -1.0
YAW_KI = 0
YAW_KD = 20.0
YAW_TARGET = -171 - YAW_TARGET_OFFSET
YAW_ACCEPTABLE_ERROR = 1

PID_STATUS = {"HEAVE": True, "PITCH": True, "YAW": True, "ROLL": True}
SURGE_TIME, SWAY_TIME = 10, 10
PRE_SURGE_TIME = 0
SURGE_THRUST, SWAY_THRUST = 15, -15
PRE_SURGE_THRUST = 15
ACTIVITY_STAT = True

# ---------------------------------------------------------------------------------------------------
# STATE MACHINE
# ---------------------------------------------------------------------------------------------------
class GateTask(StateMachine):
    waiting = State(initial=True, value=0)
    initializing_sensors = State(value=1)
    enabling_pids = State(value=2)
    pre_surge = State(value=3)
    wait_to_sway = State(value=4)
    adjust_sway = State(value=5)
    adjust_heave = State(value=6)
    surge = State(value=7)
    surge_back = State(value=8)
    blind_surge = State(value=9)
    surface = State(value=10)
    finished = State(final=True,value=11)
    wait_to_yaw = State(value=12) # Added missing state definition implied by transitions
    check_surge = State(value=13) # Added missing state definition implied by transitions

    # Transitions
    start_initializing_sensors = waiting.to(initializing_sensors)
    initializing_sensors_to_enabling_pids = initializing_sensors.to(enabling_pids)
    enabling_pids_to_pre_surge = enabling_pids.to(pre_surge)
    pre_surge_to_wait_to_sway = pre_surge.to(wait_to_sway)
    
    wait_to_sway_to_adjust_sway = wait_to_sway.to(adjust_sway)
    wait_to_sway_to_wait_to_yaw = wait_to_sway.to(wait_to_yaw)

    wait_to_yaw_to_check_surge = wait_to_yaw.to(check_surge)
    wait_to_yaw_to_adjust_sway = wait_to_yaw.to(adjust_sway)
    
    adjust_sway_to_adjust_heave = adjust_sway.to(adjust_heave)
    adjust_sway_to_surge = adjust_sway.to(surge)
    adjust_sway_to_surge_back = adjust_sway.to(surge_back) # Proximity trigger
    adjust_sway_to_wait_to_yaw = adjust_sway.to(wait_to_yaw)
    adjust_sway_to_check_surge = adjust_sway.to(check_surge)
    
    adjust_heave_to_surge = adjust_heave.to(surge)
    adjust_heave_to_adjust_sway = adjust_heave.to(adjust_sway)
    adjust_heave_to_surge_back = adjust_heave.to(surge_back) # Proximity trigger
    
    surge_to_adjust_heave = surge.to(adjust_heave)
    surge_to_adjust_sway = surge.to(adjust_sway)
    surge_to_blind_surge = surge.to(blind_surge)
    surge_to_surge_back = surge.to(surge_back) # Proximity trigger
    surge_to_wait_to_yaw = surge.to(wait_to_yaw)
    surge_to_check_surge = surge.to(check_surge)
    
    surge_back_to_adjust_sway = surge_back.to(adjust_sway)
    surge_back_to_adjust_heave = surge_back.to(adjust_heave)
    surge_back_to_wait_to_sway = surge_back.to(wait_to_sway) # Timer ran out trigger
    surge_back_to_surge = surge_back.to(surge)
    
    check_surge_to_surge_back = check_surge.to(surge_back)
    check_surge_to_wait_to_yaw = check_surge.to(wait_to_yaw)
    check_surge_to_surge = check_surge.to(surge)
    
    blind_surge_to_wait_to_sway = blind_surge.to(wait_to_sway)
    blind_surge_to_surface = blind_surge.to(surface)
    surface_to_finished = surface.to(finished)

    def __init__(self):
        self.m = MotionController()
        self.ledpub = rospy.Publisher('/control/led', Int16, queue_size=5)
        self.target_detected_event = threading.Event()
        
        self.current_depth = None
        self.yaw_lock = None
        self.current_yaw = None
        self.target_gate_box = None
        self.gate_area = 0
        self.err_x = 0
        self.err_y = 0
        self.gate_crossed = 0
        self.timer = None
        self.close_pole_detected = False
        
        super().__init__()

    # --- Callbacks ---
    def hybrid_callback(self, msg):
        try:
            data = json.loads(msg.data)
            
            # Proximity Check via Legacy CV
            self.close_pole_detected = (data.get("cv_v_poles", 0) > 0 or data.get("cv_h_poles", 0) > 0)
            
            # YOLO Gate Tracking
            yolo_dets = data.get("yolo_detections", [])
            valid_boxes = []
            
            for det in yolo_dets:
                x1, y1, x2, y2 = det["bbox"]
                area = (x2 - x1) * (y2 - y1)
                
                # Ignore screen edge noise
                if (x1 < 20 and y1 < 20) and (x2 > 460 and y2 > 460):
                    continue 
                
                if area >= YOLO_AREA_MIN_THRESHOLD:
                    valid_boxes.append({'box': [x1, y1, x2, y2], 'area': area})

            if valid_boxes:
                print(".", end = '')
                
                # --- REFLECTION FILTER ---
                non_reflection_boxes = []
                for i, boxA in enumerate(valid_boxes):
                    x1_a, y1_a, x2_a, y2_a = boxA['box']
                    cx_a = (x1_a + x2_a) / 2  # Find the Center X of Box A
                    is_reflection = False
                    
                    for j, boxB in enumerate(valid_boxes):
                        if i == j: continue
                        x1_b, y1_b, x2_b, y2_b = boxB['box']
                        
                        # 1. Check if Box A's center falls inside Box B's horizontal edges
                        is_x_aligned = (x1_b <= cx_a <= x2_b)
                        
                        # 2. Check if Box A is the reflection (above Box B)
                        if is_x_aligned and y1_a < y1_b and y2_a < (y1_b + 80):
                            is_reflection = True
                            break
                            
                    if not is_reflection:
                    	non_reflection_boxes.append(boxA)
                
                # Fallback just in case everything gets falsely flagged
                if not non_reflection_boxes:
                    non_reflection_boxes = valid_boxes
                    
                # Pick the largest area from the remaining legitimate boxes
                best_candidate = max(non_reflection_boxes, key=lambda b: b['area'])
                
                self.target_gate_box = best_candidate['box']
                self.gate_area = best_candidate['area']
                
                tx1, ty1, tx2, ty2 = self.target_gate_box
                self.err_x = ((tx1 + tx2) / 2) - CENTER_X
                self.err_y = ((ty1 + ty2) / 2) - CENTER_Y
                self.target_detected_event.set()
            else:
                self.target_gate_box = None
                self.target_detected_event.clear()
                
        except Exception as e:
            rospy.logerr(f"JSON parsing error: {e}")

    # --- State Logic ---
    def on_enter_waiting(self):
        print("Waiting to start.")
        self.m.start()
        time.sleep(0.5)
        self.start_initializing_sensors()

    def on_depth(self, depth):
        self.current_depth = depth.data
        self.m.set_current_point(DoF.HEAVE, depth.data)
    
    def on_orientation(self, vec):
        self.current_yaw = vec.z
        self.m.set_current_point(DoF.YAW, vec.z)

    def set_yaw(self, angle):
        self.m.set_target_point(DoF.YAW, angle)
        while not rospy.is_shutdown() and (self.current_yaw is None or abs(self.current_yaw - angle) > YAW_ACCEPTABLE_ERROR*3):
            time.sleep(0.1)
    
    def set_yaw_slow(self, angle):
        self.target_detected_event.clear()
        angle_to_turn = angle-self.current_yaw
        for i in range(int(angle_to_turn)):
            if(self.target_detected_event.is_set()):
                break
            if(angle_to_turn > 0):
                self.m.set_target_point(DoF.YAW, self.current_yaw+1)
            else:
                self.m.set_target_point(DoF.YAW, self.current_yaw-1)
            time.sleep(0.1)
            
    def set_heave(self, depth):
        self.m.set_target_point(DoF.HEAVE, depth)
        while not rospy.is_shutdown() and (self.current_depth is None or abs(self.current_depth - depth) > HEAVE_ACCEPTABLE_ERROR*3):
            time.sleep(0.1)

    def on_enter_initializing_sensors(self):
        print("Initializing Sensors...")
        rospy.Subscriber(f"/{DATA_SOURCE}/orientation", Vector3, self.on_orientation)
        rospy.Subscriber(f"/{DATA_SOURCE}/depth", Float32, self.on_depth)
        
        # Hybrid publisher topic
        rospy.Subscriber('/hybrid_results', String, self.hybrid_callback, queue_size=1)

        self.ledpub.publish(1)
        time.sleep(3)

        samples = []
        while self.current_yaw is None and not rospy.is_shutdown(): time.sleep(0.1)
        
        start_t = time.time()
        while time.time() - start_t < 1:
            samples.append(self.current_yaw)
            time.sleep(0.1)
        
        avg_yaw = sum([(x - 360 if x >= 180 else x) for x in samples]) / len(samples)
        self.yaw_lock = (avg_yaw - 5) % 360
        print(f"Yaw locked at: {self.yaw_lock}")
        self.initializing_sensors_to_enabling_pids()

    def on_enter_enabling_pids(self):
        self.ledpub.publish(9)
        if PID_STATUS["HEAVE"]:
            print("Heave PID")
            self.m.set_pid_constants(DoF.HEAVE, HEAVE_KP, HEAVE_KI, HEAVE_KD, HEAVE_ACCEPTABLE_ERROR, HEAVE_OFFSET)
            self.m.set_pid_limits(DoF.HEAVE, -10, 10, -25, 25)
            self.m.set_control_mode(DoF.HEAVE, ControlMode.CLOSED_LOOP)
            self.set_heave(HEAVE_TARGET)
            time.sleep(1.5)

        if PID_STATUS["PITCH"]:
            print("PITCH PID")
            self.m.set_pid_constants(DoF.PITCH, PITCH_KP, PITCH_KI, PITCH_KD, PITCH_ACCEPTABLE_ERROR, PITCH_OFFSET)
            self.m.set_pid_limits(DoF.PITCH, -10, 10, -25, 25)
            self.m.set_control_mode(DoF.PITCH, ControlMode.CLOSED_LOOP)
            self.m.set_target_point(DoF.PITCH, PITCH_TARGET)
            time.sleep(0.5)

        if PID_STATUS["ROLL"]:
            print("Roll PID")
            self.m.set_pid_constants(DoF.ROLL, ROLL_KP, ROLL_KI, ROLL_KD, ROLL_ACCEPTABLE_ERROR)
            self.m.set_pid_limits(DoF.ROLL, -10, 10, -25, 25)
            self.m.set_control_mode(DoF.ROLL, ControlMode.CLOSED_LOOP)
            self.m.set_target_point(DoF.ROLL, ROLL_TARGET)
            time.sleep(0.5)

        if PID_STATUS["YAW"]:
            print("Yaw PID")
            self.m.set_pid_constants(DoF.YAW, YAW_KP, YAW_KI, YAW_KD, YAW_ACCEPTABLE_ERROR)
            self.m.set_pid_limits(DoF.YAW, -10, 10, -25, 25)
            self.m.set_control_mode(DoF.YAW, ControlMode.CLOSED_LOOP)
            self.set_yaw(self.yaw_lock)
            time.sleep(1.5)
            
        self.enabling_pids_to_pre_surge()

    def on_enter_pre_surge(self):
        print("Pre Surge")
        self.m.set_thrust(DoF.SURGE, PRE_SURGE_THRUST)
        time.sleep(PRE_SURGE_TIME)
        self.m.set_thrust(DoF.SURGE, 0)
        self.pre_surge_to_wait_to_sway()
        time.sleep(1)
        
    def on_enter_wait_to_sway(self):
        global SWAY_THRUST
        print("Orienting to original forward")
        self.set_yaw(self.yaw_lock)
        time.sleep(1.5)
        print("Searching for gate Using Sway")
        self.target_detected_event.clear()
        cycle = False
        def sway_search():
            nonlocal cycle
            for thrust in [SWAY_THRUST, -SWAY_THRUST, -SWAY_THRUST]:
                print("Thrust: ", thrust)
                self.m.set_thrust(DoF.SWAY, thrust)
                if self.target_detected_event.wait(SWAY_TIME):
                    self.m.set_thrust(DoF.SWAY, 0)
                    return
            cycle = True
            self.m.set_thrust(DoF.SWAY, 0)
    
        self.timer = threading.Thread(target=sway_search)
        self.timer.start()
        
        while not self.target_detected_event.is_set() and not rospy.is_shutdown():
            if cycle==True:
                self.wait_to_sway_to_wait_to_yaw()
                return
            time.sleep(0.05)
        
        self.wait_to_sway_to_adjust_sway()
    
    def on_enter_wait_to_yaw(self):
        print("Searching for gate Using Yaw")
        self.target_detected_event.clear()
        cycle = False
        def yaw_thread_1():
            self.set_yaw_slow(self.current_yaw+15)
            
        def yaw_thread_2():
            self.set_yaw_slow(self.current_yaw-30)
            
        def yaw_search():
            nonlocal cycle
            self.timer = threading.Thread(target=yaw_thread_1)
            self.timer.start()
            if self.target_detected_event.wait(1.5):
                self.set_yaw(self.current_yaw)
                time.sleep(1)
                return
            self.timer = threading.Thread(target=yaw_thread_2)
            self.timer.start()
            if self.target_detected_event.wait(1.5):
                self.set_yaw(self.current_yaw)
                time.sleep(1)
                return
            self.timer = threading.Thread(target=yaw_thread_1)
            self.timer.start()
            if self.target_detected_event.wait(3):
                self.set_yaw(self.current_yaw)
                time.sleep(1)
                return
            self.set_yaw(self.yaw_lock)
            time.sleep(1)
            cycle = True

        self.timer = threading.Thread(target=yaw_search)
        self.timer.start()
        
        while not self.target_detected_event.is_set() and not rospy.is_shutdown():
            if cycle==True:
                self.wait_to_yaw_to_check_surge()
                return
            time.sleep(2)
        
        self.wait_to_yaw_to_adjust_sway()
    
    def on_enter_adjusting_yaw(self, t, thrust,error):
        self.ledpub.publish(146)
        print("Adjusting yaw.")
        if not self.running:
            self.running = True
            yaw_direction = 1 if error > 0 else -0.9
            self.yaw_thread = threading.Thread(target=self.apply_yaw, args=(t,thrust,yaw_direction), daemon=True)
            self.yaw_thread.start()

    def on_exit_adjusting_yaw(self):
        self.running = False
        if self.yaw_thread and self.yaw_thread.is_alive():
            self.yaw_thread.join()
        self.m.set_thrust(DoF.YAW, RESTING_YAW_THRUST)
        print("Yaw adjustment stopped, thrust set to 0")
        
    def on_enter_check_surge(self):
        print("Check Surging Forward")
        self.target_detected_event.clear()
        cycle = False
        def check_surge_forward():
            nonlocal cycle
            self.m.set_thrust(DoF.SURGE, 50)
            if self.target_detected_event.wait(2):
                self.m.set_thrust(DoF.SURGE, 0)
                return
            cycle = True

        self.timer = threading.Thread(target=check_surge_forward)
        self.timer.start() # <--- Indent this line 4 spaces further
	
        while not rospy.is_shutdown() and not self.target_detected_event.is_set():
            if self.close_pole_detected:
                self.m.set_thrust(DoF.SURGE, 0)
                self.check_surge_to_surge_back()
                return
            
            if cycle == True:
                self.m.set_thrust(DoF.SURGE, 0)
                self.check_surge_to_wait_to_yaw()
                return
            time.sleep(0.05)
                
        self.check_surge_to_surge()

    def on_enter_adjust_sway(self):
        print("Adjusting Sway")
        while not rospy.is_shutdown():
            if self.close_pole_detected:
                self.m.set_thrust(DoF.SWAY, 0)
                self.adjust_sway_to_surge_back()
                break

            if not self.target_gate_box:
                self.m.set_thrust(DoF.SWAY, 0)
                time.sleep(1)
                #self.adjust_sway_to_wait_to_yaw()
                self.adjust_sway_to_check_surge()
                break

            if abs(self.err_x) <= DEADZONE_X:
                self.m.set_thrust(DoF.SWAY, 0)
                self.adjust_sway_to_surge()
                break
            else:
                self.m.set_thrust(DoF.SWAY, SWAY_THRUST if self.err_x > 0 else -SWAY_THRUST)
                time.sleep(0.9)
            time.sleep(0.1)

    def on_enter_adjust_heave(self):
        print("Adjusting Heave")
        while not rospy.is_shutdown():
            if self.close_pole_detected:
                self.adjust_heave_to_surge_back()
                break

            if not self.target_gate_box:
                time.sleep(0.1); continue

            if abs(self.err_y) <= DEADZONE_Y:
                if abs(self.err_x) > DEADZONE_X: self.adjust_heave_to_adjust_sway()
                else: self.adjust_heave_to_surge()
                break
            else:
                self.set_heave(self.current_depth + (0.05 if self.err_y > 0 else -0.05))
                time.sleep(0.5)
            time.sleep(0.5)

    def on_enter_surge(self):
        print("Surging Forward")
        while not rospy.is_shutdown():
            if self.close_pole_detected:
                self.m.set_thrust(DoF.SURGE, 0)
                self.surge_to_surge_back()
                break

            if not self.target_gate_box:
                self.m.set_thrust(DoF.SURGE, 0)
                #self.surge_to_wait_to_yaw()
                self.surge_to_check_surge()
                break
                
            if self.gate_area > YOLO_AREA_BLIND_SURGE_THRESHOLD:
                self.m.set_thrust(DoF.SURGE, 0)
                print(self.gate_area)
                self.set_yaw(self.current_yaw)
                self.surge_to_blind_surge()
                break
            
            if abs(self.err_x) > DEADZONE_X:
                self.m.set_thrust(DoF.SURGE, 0); self.surge_to_adjust_sway(); break
            else:
                self.m.set_thrust(DoF.SURGE, SURGE_THRUST)
            time.sleep(0.1)

    def on_enter_surge_back(self):
        print("PROXIMITY ALERT! Surging Back...")
        start_t = time.time()
        max_back_time = 4.0 # Maximum seconds to reverse before giving up
        
        # Apply reverse thrust
        self.m.set_thrust(DoF.SURGE, -SURGE_THRUST)
        
        while not rospy.is_shutdown():
            elapsed = time.time() - start_t
            
            # 1. Check if we have backed up enough to clear the close pole
            if not self.close_pole_detected:
                self.m.set_thrust(DoF.SURGE, 0)
                print("Clear of pole. Attempting realignment...")
                if self.target_gate_box:
                    if abs(self.err_x) > DEADZONE_X:
                        self.surge_back_to_adjust_sway()
                    else:
                        self.surge_back_to_surge()
                else:
                    self.surge_back_to_wait_to_sway()
                break
                
            # 2. Check if timer ran out (likely drifted laterally)
            if elapsed > max_back_time:
                self.m.set_thrust(DoF.SURGE, 0)
                print("Surge back timeout. Resetting to sway search.")
                self.surge_back_to_wait_to_sway()
                break
                
            time.sleep(0.1)

    def on_enter_blind_surge(self):
        print("Blind Surge State - Committed")
        self.m.set_thrust(DoF.SURGE, SURGE_THRUST)
        time.sleep(SURGE_TIME)
        self.m.set_thrust(DoF.SURGE, 0)
        self.gate_crossed += 1
        self.blind_surge_to_surface() if self.gate_crossed >= 1 else self.blind_surge_to_wait_to_sway()

    def on_enter_surface(self):
        print("Surfacing...")
        for dof in [DoF.YAW, DoF.ROLL, DoF.PITCH, DoF.HEAVE]:
            self.m.set_control_mode(dof, ControlMode.OPEN_LOOP)
        self.m.set_thrust(DoF.HEAVE, -50)
        time.sleep(2)
        self.m.set_thrust(DoF.HEAVE, 0)
        self.surface_to_finished()

    def on_enter_finished(self):
        print("Task Finished")
        exit(0)

if __name__ == "__main__":
    try:
        #rospy.init_node('gate_task', anonymous=True)
        task = GateTask()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
