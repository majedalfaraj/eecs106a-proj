"""Every topic, service and frame name in one place. Import these instead of typing strings."""

# RealSense (same names as Lab 5 / rs_launch.py defaults with align_depth enabled)
COLOR_IMAGE = '/camera/camera/color/image_raw'
ALIGNED_DEPTH = '/camera/camera/aligned_depth_to_color/image_raw'
COLOR_INFO = '/camera/camera/color/camera_info'

# Robot
JOINT_STATES = '/joint_states'
ARM_VELOCITY_CMD = '/forward_velocity_controller/commands'   # only safety_filter publishes here
TOGGLE_GRIPPER = '/toggle_gripper'                            # std_srvs/Trigger (course gripper node)

# Catcher
MEASUREMENT = '/catcher/rocket/measurement'   # catcher_interfaces/RocketMeasurement
ROCKET_STATE = '/catcher/rocket/state'        # catcher_interfaces/RocketState
REFERENCE = '/catcher/reference'              # catcher_interfaces/GripperReference
READINESS = '/catcher/readiness'              # catcher_interfaces/Readiness
MODE = '/catcher/mode'                        # catcher_interfaces/CatcherMode (transient local)
JOINT_VEL_CMD = '/catcher/joint_vel_cmd'      # std_msgs/Float64MultiArray, controller -> safety_filter
GRIPPER_STATE = '/catcher/gripper/state'      # std_msgs/String (see GRIPPER_STATES)
GRIPPER_OPEN = '/catcher/gripper/open'        # std_srvs/Trigger
GRIPPER_CLOSE = '/catcher/gripper/close'      # std_srvs/Trigger
STOP = '/catcher/stop'                        # std_msgs/Empty -> safety_filter latches zeros
OPERATOR = '/catcher/operator'            # std_msgs/String: 'g' start | 'r' release | 'x' stop | 'reset'
STOP_RESET = '/catcher/stop_reset'            # std_srvs/Trigger -> safety_filter unlatches
SAFETY_STATUS = '/catcher/safety/status'      # std_msgs/String: 'ok' | 'watchdog' | 'workspace' | 'latched' | 'no_joint_states'
DEBUG_MARKERS = '/catcher/markers'            # visualization_msgs/MarkerArray (anyone may add, use own namespace)

# Values of GRIPPER_STATE
GRIPPER_STATES = ('unknown', 'open', 'opening', 'closing', 'closed', 'holding', 'missed', 'slipped')

# Supervisor states (same strings as CatcherMode constants)
STATES = ('INIT', 'SEARCH', 'TRACK', 'APPROACH', 'CLAMP', 'VERIFY', 'BRAKE', 'HOLD', 'RETREAT', 'SAFE_STOP')

# Frames
BASE_FRAME = 'base_link'
WRIST_FRAME = 'wrist_3_link'
CAMERA_FRAME = 'camera_color_optical_frame'
TCP_FRAME = 'grasp_tcp'
