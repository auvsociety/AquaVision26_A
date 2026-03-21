#!/usr/bin/env python3
import rospy, cv2, threading, time
import numpy as np
from statemachine import StateMachine, State
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Float32MultiArray, Int16, Float32
from geometry_msgs.msg import Vector3, Vector3Stamped
from tvmc import MotionController, DoF, ControlMode

# ---------------------------------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------------------------------
# --- NEW AREA THRESHOLDS ---
DATA_SOURCE = "sensors"

HEAVE_TARGET_OFFSET = -0.17
HEAVE_KP = 70
HEAVE_KI = 0
HEAVE_KD = -120
HEAVE_TARGET = 0.4 - HEAVE_TARGET_OFFSET     #0.95
HEAVE_ACCEPTABLE_ERROR = 0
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

YAW_TARGET_OFFSET = -10
YAW_KP = -2
YAW_KI = 1
YAW_KD = 550
YAW_TARGET = 171 - YAW_TARGET_OFFSET
YAW_ACCEPTABLE_ERROR = 0.5

PID_STATUS = {
    "HEAVE" :True,
    "YAW" :True,
    "ROLL" :False,
    "PITCH" :False
}

# ---------------------------------------------------------------------------------------------------
# STATE MACHINE
# ---------------------------------------------------------------------------------------------------
class WetTask(StateMachine):

    waiting = State(initial=True, value = 0)
    initializing_sensors = State(value = 1)
    enabling_pids = State(value = 2)
    staying_down = State(value = 3)
    surface = State(value = 4)
    finished = State(final=True)

    waiting_to_initializing_sensors = waiting.to(initializing_sensors)
    initializing_sensors_to_enabling_pids = initializing_sensors.to(enabling_pids)
    enabling_pids_to_staying_down = enabling_pids.to(staying_down)
    staying_down_to_surface = staying_down.to(surface)
    surface_to_finished = surface.to(finished)

    def __init__(self):
        self.m = MotionController()
        self.ledpub = rospy.Publisher('/control/led', Int16, queue_size=5)
        
        self.initial_orientation = [0, 0, 0]
        self.current_orientation = [0, 0, 0]
        self.current_depth = None
        self.yaw_lock = None
        self.current_yaw = None
        
        self.timer = None
        
        super(WetTask, self).__init__()     
        
    # ----------------------------------------------------------------------
    # SENSOR INITIALIZATION
    # ----------------------------------------------------------------------
    def on_enter_waiting(self):
        print("Waiting to start.")
        self.m.start()
        time.sleep(0.5)
        self.waiting_to_initializing_sensors()

    def on_depth(self, depth: Float32):
        self.current_depth = depth.data
        self.m.set_current_point(DoF.HEAVE, depth.data)
    
    def on_orientation(self, vec: Vector3Stamped):
        self.current_yaw = vec.vector.z
        self.m.set_current_point(DoF.YAW, vec.vector.z)

    def set_yaw(self, angle):
        self.yaw_lock = angle
        self.m.set_target_point(DoF.YAW, angle)
        #while (self.current_yaw is None or abs(self.current_yaw - self.yaw_lock) > YAW_ACCEPTABLE_ERROR * 3):
        time.sleep(0.1)

    def set_heave(self, depth):
        self.m.set_target_point(DoF.HEAVE, depth)
        #while (self.current_depth is None or abs(self.current_depth - depth) > HEAVE_ACCEPTABLE_ERROR * 3):
        time.sleep(0.1)

    def on_enter_initializing_sensors(self):
        print("Initializing Sensors...")
        self.orientation_sub = rospy.Subscriber("/filter/euler", Vector3Stamped, self.on_orientation)
        self.depth_sub = rospy.Subscriber(f"/{DATA_SOURCE}/depth", Float32, self.on_depth)

        self.ledpub.publish(1)
        time.sleep(3)

        samples = []
        while self.current_yaw is None: time.sleep(0.1)
        self.yaw_lock = self.current_yaw
        current_time = time.time()

        while time.time() - current_time < 1:
            samples.append(self.current_yaw)
            time.sleep(0.1)
        samples = [(x - 360 if x >= 180 else x) for x in samples]
        self.yaw_lock = (sum(samples) / len(samples))
        self.yaw_lock -= 5
        self.yaw_lock = self.yaw_lock + 360 if self.yaw_lock < 0 else self.yaw_lock
        print("Yaw locked at: ", self.yaw_lock)

        self.initializing_sensors_to_enabling_pids()
    
    def on_enter_enabling_pids(self):
        self.ledpub.publish(9)
        if PID_STATUS["HEAVE"]:
            self.m.set_pid_constants(DoF.HEAVE, HEAVE_KP, HEAVE_KI, HEAVE_KD, HEAVE_ACCEPTABLE_ERROR, HEAVE_OFFSET)
            self.m.set_pid_limits(DoF.HEAVE, -10, 10, -25, 25)
            self.m.set_control_mode(DoF.HEAVE, ControlMode.CLOSED_LOOP)
            self.set_heave(HEAVE_TARGET)
            time.sleep(1.5)

        if PID_STATUS["PITCH"]:
            self.m.set_pid_constants(DoF.PITCH, PITCH_KP, PITCH_KI, PITCH_KD, PITCH_ACCEPTABLE_ERROR, PITCH_OFFSET)
            self.m.set_pid_limits(DoF.PITCH, -10, 10, -25, 25)
            self.m.set_control_mode(DoF.PITCH, ControlMode.CLOSED_LOOP)
            self.m.set_target_point(DoF.PITCH, PITCH_TARGET)
            time.sleep(0.5)

        if PID_STATUS["ROLL"]:
            self.m.set_pid_constants(DoF.ROLL, ROLL_KP, ROLL_KI, ROLL_KD, ROLL_ACCEPTABLE_ERROR)
            self.m.set_pid_limits(DoF.ROLL, -10, 10, -25, 25)
            self.m.set_control_mode(DoF.ROLL, ControlMode.CLOSED_LOOP)
            self.m.set_target_point(DoF.ROLL, ROLL_TARGET)
            time.sleep(0.5)

        if PID_STATUS["YAW"]:
            self.m.set_pid_constants(DoF.YAW, YAW_KP, YAW_KI, YAW_KD, YAW_ACCEPTABLE_ERROR)
            self.m.set_pid_limits(DoF.YAW, -10, 10, -25, 25)
            self.m.set_control_mode(DoF.YAW, ControlMode.CLOSED_LOOP)
            self.set_yaw(self.yaw_lock)
            time.sleep(1.5)
            
        self.enabling_pids_to_staying_down()
    
    def on_enter_staying_down(self):
        print("Staying Down")
        time.sleep(20)
        self.staying_down_to_surface()
    
    def on_enter_surface(self):
        self.m.set_control_mode(DoF.YAW, ControlMode.OPEN_LOOP)
        print("Turning off yaw pid")
        time.sleep(2)
        #self.m.set_control_mode(DoF.ROLL, ControlMode.OPEN_LOOP)
        #time.sleep(1)
        #self.m.set_control_mode(DoF.PITCH, ControlMode.OPEN_LOOP)
        #time.sleep(1)
        self.surface_to_finished()

    def on_enter_finished(self):
        #time.sleep(4)
        self.m.set_control_mode(DoF.HEAVE, ControlMode.OPEN_LOOP)
        time.sleep(2)
        print("Surfacing and exiting")
        self.m.set_thrust(DoF.HEAVE, 0)
        time.sleep(4)
        exit()

if __name__ == "__main__":
    task = WetTask()
    rospy.spin()
