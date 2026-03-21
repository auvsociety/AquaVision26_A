#!/usr/bin/env python3
import time
import rospy
from std_msgs.msg import Float32
from geometry_msgs.msg import Vector3Stamped
from statemachine import StateMachine, State
from tvmc import MotionController, DoF, ControlMode

DEPTH_SOURCE = "sensors"
XSENS = "/filter/euler"

# --- NEW AREA THRESHOLDS ---
HEAVE_TARGET_OFFSET = -0.17
HEAVE_KP = 70
HEAVE_KI = 0
HEAVE_KD = -120
HEAVE_TARGET = 0.75 - HEAVE_TARGET_OFFSET
HEAVE_ACCEPTABLE_ERROR = 0
HEAVE_OFFSET = 0.0

PITCH_TARGET_OFFSET = 2
PITCH_KP = 0.8
PITCH_KI = 0
PITCH_KD = -10
PITCH_TARGET = -1 - PITCH_TARGET_OFFSET
PITCH_ACCEPTABLE_ERROR = 1
PITCH_OFFSET = 0

ROLL_KP = 0.8
ROLL_KI = 0
ROLL_KD = -10
ROLL_TARGET = 3
ROLL_ACCEPTABLE_ERROR = 1

YAW_TARGET_OFFSET = 7
YAW_KP = -2
YAW_KI = 1
YAW_KD = 550
YAW_TARGET = 171 - YAW_TARGET_OFFSET
YAW_ACCEPTABLE_ERROR = 0.5

#imp variables
#sway
SWAY_DIRECTION = 1 #1 -> SWAY RIGHT, -1 -> SWAY LEFT
SWAY_THRUST = 40
SWAY_DURATION = 10.0

#surge
SURGE_THRUST = 60
SURGE_1_DURATION = 10.0 # Set your desired 'x' time here
SURGE_2_DURATION = 20.0 # Set your desired time here

class GateTask(StateMachine):
    #states bro
    wait_to_start = State(initial=True)
    initializing_sensors = State()
    fixing_yaw = State()
    enabling_heave_pid = State()
    surging_1 = State()
    swaying = State()
    surging_2 = State()
    surfacing = State()
    finished = State(final=True)

    #transitions
    start_initializing_sensors = wait_to_start.to(initializing_sensors)
    fix_yaw = initializing_sensors.to(fixing_yaw)
    heave_down = fixing_yaw.to(enabling_heave_pid)
    start_surge_1 = enabling_heave_pid.to(surging_1)
    start_sway = surging_1.to(swaying)
    start_surge_2 = swaying.to(surging_2)
    surface = surging_2.to(surfacing)
    finish = surfacing.to(finished)

    def __init__(self):
        self.m = MotionController()
        self.orientation_sub = None
        self.depth_sub = None
        self.current_yaw = None
        self.current_depth = None
        self.yaw_lock = None
        super(GateTask, self).__init__()

    def on_depth(self, depth: Float32):
        self.current_depth = depth.data
        self.m.set_current_point(DoF.HEAVE, depth.data)

    def on_orientation(self, vec: Vector3Stamped):
        yaw = vec.vector.z
        self.current_yaw = yaw
        self.m.set_current_point(DoF.YAW, yaw)

    def on_enter_wait_to_start(self):
        print("--- State: wait_to_start ---")
        self.m.start()
        self.start_initializing_sensors()

    def on_enter_initializing_sensors(self):
        print("--- State: initializing_sensors ---")
        print("Initializing Sensors...")
        self.orientation_sub = rospy.Subscriber(
            f"{XSENS}", Vector3Stamped, self.on_orientation
        )
        self.depth_sub = rospy.Subscriber(
            f"/{DEPTH_SOURCE}/depth", Float32, self.on_depth
        )
        
        time.sleep(3)

        samples = []
        while self.current_yaw is None: 
            time.sleep(0.1)
            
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

        self.fix_yaw()

    def on_enter_fixing_yaw(self):
        print("--- State: fixing_yaw ---")
        self.m.set_pid_constants(
            DoF.YAW, YAW_KP, YAW_KI, YAW_KD, YAW_ACCEPTABLE_ERROR
        )
        self.m.set_target_point(DoF.YAW, self.yaw_lock)
        self.m.set_control_mode(DoF.YAW, ControlMode.CLOSED_LOOP)
        time.sleep(4)
        self.heave_down()

    def on_enter_enabling_heave_pid(self):
        print("--- State: enabling_heave_pid ---")
        self.m.set_pid_constants(
            DoF.HEAVE, HEAVE_KP, HEAVE_KI, HEAVE_KD, HEAVE_ACCEPTABLE_ERROR, HEAVE_OFFSET
        )
        self.m.set_pid_limits(DoF.HEAVE, -10, 10, -25, 25)
        self.m.set_target_point(DoF.HEAVE, HEAVE_TARGET)
        self.m.set_control_mode(DoF.HEAVE, ControlMode.CLOSED_LOOP)

        time.sleep(4)
        self.start_surge_1()

    def on_enter_surging_1(self):
        print(f"--- State: surging_1 (Duration: {SURGE_1_DURATION}s) ---")
        self.m.set_control_mode(DoF.SURGE, ControlMode.OPEN_LOOP)
        self.m.set_thrust(DoF.SURGE, SURGE_THRUST)
        time.sleep(SURGE_1_DURATION)
        self.m.set_thrust(DoF.SURGE, 0)
        time.sleep(1.5) # Optional pause to settle before swaying
        self.start_sway()

    def on_enter_swaying(self):
        direction_str = "RIGHT" if SWAY_DIRECTION == 1 else "LEFT"
        print(f"--- State: swaying {direction_str} (Duration: {SWAY_DURATION}s) ---")
        self.m.set_control_mode(DoF.SWAY, ControlMode.OPEN_LOOP)
        self.m.set_thrust(DoF.SWAY, SWAY_THRUST * SWAY_DIRECTION)
        time.sleep(SWAY_DURATION)
        self.m.set_thrust(DoF.SWAY, 0)
        time.sleep(1.5)
        self.start_surge_2()

    def on_enter_surging_2(self):
        print(f"--- State: surging_2 (Duration: {SURGE_2_DURATION}s) ---")
        self.m.set_control_mode(DoF.SURGE, ControlMode.OPEN_LOOP)
        self.m.set_thrust(DoF.SURGE, SURGE_THRUST)
        time.sleep(SURGE_2_DURATION)
        self.m.set_thrust(DoF.SURGE, 0)
        self.surface()

    def on_enter_surfacing(self):
        print("--- State: surfacing ---")
        self.m.set_control_mode(DoF.YAW, ControlMode.OPEN_LOOP)
        print("Stopping Yaw PID")
        time.sleep(2)
        self.finish()

    def on_enter_finished(self):
        print("--- State: finished ---")
        self.m.set_control_mode(DoF.HEAVE, ControlMode.OPEN_LOOP)
        time.sleep(2)
        self.m.set_thrust(DoF.HEAVE, 0)
        self.m.set_thrust(DoF.SWAY, 0)
        time.sleep(2)
        print("Task complete. Exiting.")
        exit()

if __name__ == "__main__":
    task = GateTask()
    rospy.spin()
