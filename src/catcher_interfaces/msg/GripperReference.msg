# Where the grasp_tcp frame should be (module 4, grasp_reference), 100 Hz.
# header.frame_id = "base_link".
std_msgs/Header header

string mode                     # the supervisor state this reference was made for (see CatcherMode)
bool active                     # false: controller must output zero velocity (no valid reference)
geometry_msgs/Pose pose         # desired grasp_tcp pose g_d in base_link
geometry_msgs/Twist twist_ff    # feedforward SPATIAL twist (Lab 7 convention): linear = v_s = pdot - w x p, angular = w
float64 standoff                # current d(t) in metres
bool reachable                  # false: pose was clamped into the workspace box
