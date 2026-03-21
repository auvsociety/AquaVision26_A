#!/usr/bin/env python3
import time
import rospy
from std_msgs.msg import Float32
from geometry_msgs.msg import Vector3Stamped
from statemachine import StateMachine, State
from tvmc import MotionController, DoF, ControlMode

DEPTH_SOURCE = "sensors"
XSENS = "/filter/euler"

#pid constants -> change as per your wish!
HEAVE_TARGET_OFFSET = -0.17
HEAVE_KP = 70
HEAVE_KI = 0
HEAVE_KD = -120
HEAVE_TARGET = 0.3 - HEAVE_TARGET_OFFSET
HEAVE_ACCEPTABLE_ERROR = 0
HEAVE_OFFSET = 0

PITCH_TARGET_OFFSET = -5
PITCH_KP = -0.25
PITCH_KI = 0
PITCH_KD = 50
PITCH_TARGET = 0 - PITCH_TARGET_OFFSET
PITCH_ACCEPTABLE_ERROR = 1
PITCH_OFFSET = 0

ROLL_KP = 0
ROLL_KI = 0
ROLL_KD = 0
ROLL_TARGET = 3
ROLL_ACCEPTABLE_ERROR = 1

YAW_TARGET_OFFSET = 7
YAW_KP = -2
YAW_KI = 1.5
YAW_KD = 550
YAW_TARGET = 245 - YAW_TARGET_OFFSET
YAW_ACCEPTABLE_ERROR = 0.05

#imp variable
HEAVE_DOWN_DURATION = 35

class WetTesting(StateMachine):
    #states bro
    wait_to_start = State(initial=True)
    initializing_sensors = State()
    enabling_heave_and_yaw_pid = State()
    surfacing = State()
    finished = State(final=True)

    #transistions
    start_initializing_sensors = wait_to_start.to(initializing_sensors)
    heave_down = initializing_sensors.to(enabling_heave_and_yaw_pid)
    surface = enabling_heave_and_yaw_pid.to(surfacing)
    finish = surfacing.to(finished)

    def __init__(self):
        self.m = MotionController()
        self.orientation_sub = None
        self.depth_sub = None
        self.current_yaw = None
        self.current_depth = None
        self.yaw_lock = None
        super(WetTesting, self).__init__()

    def on_depth(self, depth: Float32):
        self.current_depth = depth.data
        self.m.set_current_point(DoF.HEAVE, depth.data)

    def on_orientation(self, vec: Vector3Stamped):
        yaw = vec.vector.z
        self.current_yaw = yaw
        self.m.set_current_point(DoF.YAW, yaw)

    def on_enter_wait_to_start(self):
        print("[task0h] entering wait_to_start")
        self.m.start()
        self.start_initializing_sensors()

    def on_enter_initializing_sensors(self):
        print("[task0h] entering initializing_sensors")
        self.orientation_sub = rospy.Subscriber(
            f"{XSENS}", Vector3Stamped, self.on_orientation
        )
        self.depth_sub = rospy.Subscriber(
            f"/{DEPTH_SOURCE}/depth", Float32, self.on_depth
        )
        time.sleep(3)

        if self.current_yaw is not None:
            self.yaw_lock = self.current_yaw
        else:
            self.yaw_lock = YAW_TARGET

        self.heave_down()

    def on_enter_enabling_heave_and_yaw_pid(self):
        print("[task0h] entering enabling_heave_and_yaw_pid")
        #put off heave pid
        self.m.set_pid_constants(
            DoF.HEAVE, HEAVE_KP, HEAVE_KI, HEAVE_KD, HEAVE_ACCEPTABLE_ERROR, HEAVE_OFFSET
        )
        self.m.set_pid_limits(DoF.HEAVE, -10, 10, -25, 25)
        self.m.set_target_point(DoF.HEAVE, HEAVE_TARGET)
        self.m.set_control_mode(DoF.HEAVE, ControlMode.CLOSED_LOOP)

        #put off one yaw pid
        self.m.set_pid_constants(
            DoF.YAW, YAW_KP, YAW_KI, YAW_KD, YAW_ACCEPTABLE_ERROR
        )
        self.m.set_target_point(DoF.YAW, self.yaw_lock)
        self.m.set_control_mode(DoF.YAW, ControlMode.CLOSED_LOOP)

        time.sleep(HEAVE_DOWN_DURATION)
        self.surface()

    def on_enter_surfacing(self):
        print("[task0h] entering surfacing")
        self.m.set_control_mode(DoF.YAW, ControlMode.OPEN_LOOP)
        self.m.set_control_mode(DoF.HEAVE, ControlMode.OPEN_LOOP)
        time.sleep(2)
        self.m.set_thrust(DoF.HEAVE, 0)
        self.finish()

    def on_enter_finished(self):
        print("[task0h] entering finished")
        self.m.set_thrust(DoF.HEAVE, 0)
        self.m.set_thrust(DoF.SURGE, 0)
        self.m.set_thrust(DoF.SWAY, 0)

if __name__ == "__main__":
    task = WetTesting()
    rospy.spin()
