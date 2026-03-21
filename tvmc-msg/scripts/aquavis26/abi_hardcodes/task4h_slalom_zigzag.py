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
HEAVE_TARGET_OFFSET = -0.08
HEAVE_KP = -25
HEAVE_KI = 0
HEAVE_KD = 60
HEAVE_TARGET = 1.45 - HEAVE_TARGET_OFFSET
HEAVE_ACCEPTABLE_ERROR = 0.05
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
YAW_TARGET = 80 - YAW_TARGET_OFFSET
YAW_ACCEPTABLE_ERROR = 0.05

#imp variables
#master sway direction -> 1 = sway right first, -1 = sway left first
INITIAL_DIRECTION = 1

#sway
SWAY_THRUST = 40
INITIAL_SWAY_DURATION = 3.0
BIG_SWAY_DURATION = 5.0

#surge
SURGE_THRUST = 50
SURGE_DURATION = 6.0

class SlalomZigzag(StateMachine):
    #states bro
    wait_to_start = State(initial=True)
    initializing_sensors = State()
    fixing_yaw = State()
    enabling_heave_pid = State()
    sway_1 = State()
    surge_1 = State()
    sway_2 = State()
    surge_2 = State()
    sway_3 = State()
    surge_3 = State()
    sway_4 = State()
    surge_4 = State()
    surfacing = State()
    finished = State(final=True)

    #transistions
    start_initializing_sensors = wait_to_start.to(initializing_sensors)
    fix_yaw = initializing_sensors.to(fixing_yaw)
    heave_down = fixing_yaw.to(enabling_heave_pid)
    start_sway_1 = enabling_heave_pid.to(sway_1)
    start_surge_1 = sway_1.to(surge_1)
    start_sway_2 = surge_1.to(sway_2)
    start_surge_2 = sway_2.to(surge_2)
    start_sway_3 = surge_2.to(sway_3)
    start_surge_3 = sway_3.to(surge_3)
    start_sway_4 = surge_3.to(sway_4)
    start_surge_4 = sway_4.to(surge_4)
    surface = surge_4.to(surfacing)
    finish = surfacing.to(finished)

    def __init__(self):
        self.m = MotionController()
        self.orientation_sub = None
        self.depth_sub = None
        self.current_yaw = None
        self.current_depth = None
        self.yaw_lock = None
        super(SlalomZigzag, self).__init__()

    def on_depth(self, depth: Float32):
        self.current_depth = depth.data
        self.m.set_current_point(DoF.HEAVE, depth.data)

    def on_orientation(self, vec: Vector3Stamped):
        yaw = vec.vector.z + 180
        self.current_yaw = yaw
        self.m.set_current_point(DoF.YAW, yaw)

    def on_enter_wait_to_start(self):
        print("[task4h_zigzag] entering wait_to_start")
        self.m.start()
        self.start_initializing_sensors()

    def on_enter_initializing_sensors(self):
        print("[task4h_zigzag] entering initializing_sensors")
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

        self.fix_yaw()

    def on_enter_fixing_yaw(self):
        print("[task4h_zigzag] entering fixing_yaw")
        self.m.set_pid_constants(
            DoF.YAW, YAW_KP, YAW_KI, YAW_KD, YAW_ACCEPTABLE_ERROR
        )
        self.m.set_target_point(DoF.YAW, self.yaw_lock)
        self.m.set_control_mode(DoF.YAW, ControlMode.CLOSED_LOOP)
        self.heave_down()

    def on_enter_enabling_heave_pid(self):
        print("[task4h_zigzag] entering enabling_heave_pid")
        self.m.set_pid_constants(
            DoF.HEAVE, HEAVE_KP, HEAVE_KI, HEAVE_KD, HEAVE_ACCEPTABLE_ERROR, HEAVE_OFFSET
        )
        self.m.set_pid_limits(DoF.HEAVE, -10, 10, -25, 25)
        self.m.set_target_point(DoF.HEAVE, HEAVE_TARGET)
        self.m.set_control_mode(DoF.HEAVE, ControlMode.CLOSED_LOOP)

        while (
            self.current_depth is None
            or abs(self.current_depth - HEAVE_TARGET) > HEAVE_ACCEPTABLE_ERROR * 3
        ):
            time.sleep(0.1)

        time.sleep(2)
        self.start_sway_1()

    def on_enter_sway_1(self):
        print("[task4h_zigzag] entering sway_1")
        self.m.set_control_mode(DoF.SWAY, ControlMode.OPEN_LOOP)
        self.m.set_thrust(DoF.SWAY, SWAY_THRUST * INITIAL_DIRECTION)
        time.sleep(INITIAL_SWAY_DURATION)
        self.m.set_thrust(DoF.SWAY, 0)
        time.sleep(1.5)
        self.start_surge_1()

    def on_enter_surge_1(self):
        print("[task4h_zigzag] entering surge_1")
        self.m.set_control_mode(DoF.SURGE, ControlMode.OPEN_LOOP)
        self.m.set_thrust(DoF.SURGE, SURGE_THRUST)
        time.sleep(SURGE_DURATION)
        self.m.set_thrust(DoF.SURGE, 0)
        self.start_sway_2()

    def on_enter_sway_2(self):
        print("[task4h_zigzag] entering sway_2")
        self.m.set_control_mode(DoF.SWAY, ControlMode.OPEN_LOOP)
        self.m.set_thrust(DoF.SWAY, SWAY_THRUST * INITIAL_DIRECTION * -1)
        time.sleep(BIG_SWAY_DURATION)
        self.m.set_thrust(DoF.SWAY, 0)
        time.sleep(1.5)
        self.start_surge_2()

    def on_enter_surge_2(self):
        print("[task4h_zigzag] entering surge_2")
        self.m.set_control_mode(DoF.SURGE, ControlMode.OPEN_LOOP)
        self.m.set_thrust(DoF.SURGE, SURGE_THRUST)
        time.sleep(SURGE_DURATION)
        self.m.set_thrust(DoF.SURGE, 0)
        self.start_sway_3()

    def on_enter_sway_3(self):
        print("[task4h_zigzag] entering sway_3")
        self.m.set_control_mode(DoF.SWAY, ControlMode.OPEN_LOOP)
        self.m.set_thrust(DoF.SWAY, SWAY_THRUST * INITIAL_DIRECTION)
        time.sleep(BIG_SWAY_DURATION)
        self.m.set_thrust(DoF.SWAY, 0)
        time.sleep(1.5)
        self.start_surge_3()

    def on_enter_surge_3(self):
        print("[task4h_zigzag] entering surge_3")
        self.m.set_control_mode(DoF.SURGE, ControlMode.OPEN_LOOP)
        self.m.set_thrust(DoF.SURGE, SURGE_THRUST)
        time.sleep(SURGE_DURATION)
        self.m.set_thrust(DoF.SURGE, 0)
        self.start_sway_4()

    def on_enter_sway_4(self):
        print("[task4h_zigzag] entering sway_4")
        self.m.set_control_mode(DoF.SWAY, ControlMode.OPEN_LOOP)
        self.m.set_thrust(DoF.SWAY, SWAY_THRUST * INITIAL_DIRECTION * -1)
        time.sleep(BIG_SWAY_DURATION)
        self.m.set_thrust(DoF.SWAY, 0)
        time.sleep(1.5)
        self.start_surge_4()

    def on_enter_surge_4(self):
        print("[task4h_zigzag] entering surge_4")
        self.m.set_control_mode(DoF.SURGE, ControlMode.OPEN_LOOP)
        self.m.set_thrust(DoF.SURGE, SURGE_THRUST)
        time.sleep(SURGE_DURATION)
        self.m.set_thrust(DoF.SURGE, 0)
        self.surface()

    def on_enter_surfacing(self):
        print("[task4h_zigzag] entering surfacing")
        self.m.set_control_mode(DoF.YAW, ControlMode.OPEN_LOOP)
        self.m.set_control_mode(DoF.HEAVE, ControlMode.OPEN_LOOP)
        self.m.set_control_mode(DoF.SURGE, ControlMode.OPEN_LOOP)
        self.m.set_control_mode(DoF.SWAY, ControlMode.OPEN_LOOP)
        self.m.set_thrust(DoF.HEAVE, 0)
        self.m.set_thrust(DoF.SURGE, 0)
        self.m.set_thrust(DoF.SWAY, 0)
        self.finish()

    def on_enter_finished(self):
        print("[task4h_zigzag] entering finished")
        self.m.set_thrust(DoF.HEAVE, 0)
        self.m.set_thrust(DoF.SURGE, 0)
        self.m.set_thrust(DoF.SWAY, 0)

if __name__ == "__main__":
    task = SlalomZigzag()
    rospy.spin()
