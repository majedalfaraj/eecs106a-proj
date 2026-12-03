# Lock-on quality (module 5, readiness_monitor), 100 Hz.
std_msgs/Header header

float64 position_error       # |p_d - p| of grasp_tcp (m)
float64 orientation_error    # angle of R_d R^T (rad)
float64 relative_speed       # |pdot_d - pdot_tcp|: reference point velocity minus gripper point velocity (m/s)
float64 measurement_age      # s
float64 detection_rate       # 0..1
float64 fit_residual         # m
float64 rocket_speed         # |v_rocket| (m/s)
bool reachable

string[] check_names         # same order as check_passed
bool[] check_passed
float64 score                # min_i clip(1 - x_i / x_i_max, 0, 1)
float64 held_time            # how long all checks have passed continuously (s)
bool ready                   # all checks passed for >= hold_time
bool abort                   # some check beyond abort_factor * threshold (meaningful in APPROACH)
