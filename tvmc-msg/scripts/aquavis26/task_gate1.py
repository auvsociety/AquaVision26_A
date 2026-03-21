#!/usr/bin/env python3
import rospy
import sys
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

YAW_TARGET_OFFSET = -17
YAW_KP = -2
YAW_KI = 1
YAW_KD = 550
YAW_TARGET = 171 - YAW_TARGET_OFFSET
YAW_ACCEPTABLE_ERROR = 0.5

# --- IMP VARIABLES ---
# Sway
SWAY_DIRECTION = -1 # 1 -> SWAY RIGHT, -1 -> SWAY LEFT
SWAY_THRUST = 40
SWAY_DURATION = 10.0

# Surge
SURGE_THRUST = 50
SURGE_1_DURATION = 10.0 # Set your desired 'x' time here
SURGE_2_DURATION = 20.0 # Set your desired time here


class GateTask(StateMachine):
    # --- STATES ---
    wait_to_start = State(initial=True)
    initializing_sensors = State()
    fixing_yaw = State()
    enabling_heave_pid = State()
    surging_1 = State()
    swaying = State()
    surging_2 = State()
    surfacing = State()
    finished = State(final=True)

    # --- TRANSITIONS ---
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

    # --- SENSOR CALLBACKS ---
    def on_depth(self, depth: Float32):
        self.current_depth = depth.data
        self.m.set_current_point(DoF.HEAVE, depth.data)

    def on_orientation(self, vec: Vector3Stamped):
        yaw = vec.vector.z
        self.current_yaw = yaw
        self.m.set_current_point(DoF.YAW, yaw)

    # --- STATE ENTRY ACTIONS ---
    def on_enter_wait_to_start(self):
        print("--- State: wait_to_start ---")
        self.m.start()

    def on_enter_initializing_sensors(self):
        print("--- State: initializing_sensors ---")
        self.orientation_sub = rospy.Subscriber(f"{XSENS}", Vector3Stamped, self.on_orientation)
        self.depth_sub = rospy.Subscriber(f"/{DEPTH_SOURCE}/depth", Float32, self.on_depth)

    def on_enter_fixing_yaw(self):
        print("--- State: fixing_yaw ---")
        # Grab the yaw lock safely
        if self.current_yaw is not None:
            self.yaw_lock = self.current_yaw
        else:
            self.yaw_lock = self.current_yaw # Safe fallback if sensor hasn't published yet
            print("WARNING: No yaw data received yet, locking to 0.0")

        self.m.set_pid_constants(DoF.YAW, YAW_KP, YAW_KI, YAW_KD, YAW_ACCEPTABLE_ERROR)
        self.m.set_target_point(DoF.YAW, self.yaw_lock)
        self.m.set_control_mode(DoF.YAW, ControlMode.CLOSED_LOOP)

    def on_enter_enabling_heave_pid(self):
        print("--- State: enabling_heave_pid ---")
        self.m.set_pid_constants(DoF.HEAVE, HEAVE_KP, HEAVE_KI, HEAVE_KD, HEAVE_ACCEPTABLE_ERROR, HEAVE_OFFSET)
        self.m.set_pid_limits(DoF.HEAVE, -10, 10, -25, 25)
        self.m.set_target_point(DoF.HEAVE, HEAVE_TARGET)
        self.m.set_control_mode(DoF.HEAVE, ControlMode.CLOSED_LOOP)

    def on_enter_surging_1(self):
        print(f"--- State: surging_1 (Duration: {SURGE_1_DURATION}s) ---")
        self.m.set_control_mode(DoF.SURGE, ControlMode.OPEN_LOOP)
        self.m.set_thrust(DoF.SURGE, SURGE_THRUST)

    def on_enter_swaying(self):
        direction_str = "RIGHT" if SWAY_DIRECTION == 1 else "LEFT"
        print(f"--- State: swaying {direction_str} (Duration: {SWAY_DURATION}s) ---")
        self.m.set_control_mode(DoF.SWAY, ControlMode.OPEN_LOOP)
        self.m.set_thrust(DoF.SWAY, SWAY_THRUST * SWAY_DIRECTION)

    def on_enter_surging_2(self):
        print(f"--- State: surging_2 (Duration: {SURGE_2_DURATION}s) ---")
        self.m.set_control_mode(DoF.SURGE, ControlMode.OPEN_LOOP)
        self.m.set_thrust(DoF.SURGE, SURGE_THRUST)

    def on_enter_surfacing(self):
        print("--- State: surfacing ---")
        self.m.set_control_mode(DoF.YAW, ControlMode.OPEN_LOOP)
        print("Stopping Yaw PID")

    def on_enter_finished(self):
        print("--- State: finished ---")
        self.m.set_control_mode(DoF.HEAVE, ControlMode.OPEN_LOOP)
        self.m.set_thrust(DoF.HEAVE, 0)
        self.m.set_thrust(DoF.SWAY, 0)
        print("Task complete.")

    # --- DEDICATED EXECUTION SEQUENCE ---
    def execute_mission(self):
        """Drives the state machine transitions and timing securely via ROS clock."""
        
        self.start_initializing_sensors()
        rospy.sleep(3.0) 

        self.fix_yaw()
        self.heave_down()
        rospy.sleep(2.0)

        self.start_surge_1()
        rospy.sleep(SURGE_1_DURATION)
        
        # Stop surge and settle before sway
        self.m.set_thrust(DoF.SURGE, 0) 
        rospy.sleep(1.5)

        self.start_sway()
        rospy.sleep(SWAY_DURATION)
        
        # Stop sway and settle before surge 2
        self.m.set_thrust(DoF.SWAY, 0)
        rospy.sleep(1.5)

        self.start_surge_2()
        rospy.sleep(SURGE_2_DURATION)
        
        # Stop surge before surfacing
        self.m.set_thrust(DoF.SURGE, 0)

        self.surface()
        rospy.sleep(2.0)

        self.finish()
        rospy.sleep(2.0)
        
        # Clean shutdown
        rospy.signal_shutdown("Mission execution finished successfully.") 


if __name__ == "__main__":
    # 1. Initialize the ROS node first!
    #rospy.init_node('gate_task_node', anonymous=True)
    
    # 2. Instantiate the state machine
    task = GateTask()
    
    # 3. Run the mission sequence
    try:
        task.execute_mission()
    except rospy.ROSInterruptException:
        print("Mission interrupted by ROS shutdown.")
