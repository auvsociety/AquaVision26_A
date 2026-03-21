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
HEAVE_TARGET = 0.65 - HEAVE_TARGET_OFFSET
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

YAW_TARGET_OFFSET = -37
YAW_KP = -2
YAW_KI = 1
YAW_KD = 550
YAW_TARGET = 171 - YAW_TARGET_OFFSET
YAW_ACCEPTABLE_ERROR = 0.5

#imp variables
#surge
SURGE_THRUST = 70
SURGE_DURATION = 12.0 # Set your desired forward duration here

class GateTask(StateMachine):
    #states bro
    wait_to_start = State(initial=True)
    initializing_sensors = State()
    fixing_yaw = State()
    enabling_heave_pid = State()
    surging = State()
    surfacing = State()
    finished = State(final=True)

    #transitions
    start_initializing_sensors = wait_to_start.to(initializing_sensors)
    fix_yaw = initializing_sensors.to(fixing_yaw)
    heave_down = fixing_yaw.to(enabling_heave_pid)
    start_surge = enabling_heave_pid.to(surging)
    surface = surging.to(surfacing)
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
        self.orientation_sub = rospy.Subscriber(
            f"{XSENS}", Vector3Stamped, self.on_orientation
        )
        self.depth_sub = rospy.Subscriber(
            f"/{DEPTH_SOURCE}/depth", Float32, self.on_depth
        )
        time.sleep(3)

        if self.current_yaw is not None:
            self.yaw_lock = self.current_yaw+5.0
        else:
            self.yaw_lock = self.current_yaw+5.0

        self.fix_yaw()

    def on_enter_fixing_yaw(self):
        print("--- State: fixing_yaw ---")
        self.m.set_pid_constants(
            DoF.YAW, YAW_KP, YAW_KI, YAW_KD, YAW_ACCEPTABLE_ERROR
        )
        self.m.set_target_point(DoF.YAW, self.yaw_lock)
        self.m.set_control_mode(DoF.YAW, ControlMode.CLOSED_LOOP)
        time.sleep(3)
        self.heave_down()

    def on_enter_enabling_heave_pid(self):
        print("--- State: enabling_heave_pid ---")
        self.m.set_pid_constants(
            DoF.HEAVE, HEAVE_KP, HEAVE_KI, HEAVE_KD, HEAVE_ACCEPTABLE_ERROR, HEAVE_OFFSET
        )
        self.m.set_pid_limits(DoF.HEAVE, -10, 10, -25, 25)
        self.m.set_target_point(DoF.HEAVE, HEAVE_TARGET)
        self.m.set_control_mode(DoF.HEAVE, ControlMode.CLOSED_LOOP)

        time.sleep(3)
        self.start_surge()

    def on_enter_surging(self):
        print(f"--- State: surging (Duration: {SURGE_DURATION}s) ---")
        self.m.set_control_mode(DoF.SURGE, ControlMode.OPEN_LOOP)
        time.sleep(3)
        self.m.set_thrust(DoF.SURGE, SURGE_THRUST)
        time.sleep(SURGE_DURATION)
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
        time.sleep(2)
        print("Task complete. Exiting.")
        exit()

if __name__ == "__main__":
    task = GateTask()
    rospy.spin()
