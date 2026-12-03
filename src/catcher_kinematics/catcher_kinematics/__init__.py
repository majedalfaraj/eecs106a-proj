"""Plain-Python kinematics for the Rocket Catcher (no ROS imports).

Conventions (same as the course / Lab 7):
  * A twist is a 6-vector xi = [v; w] (linear part first).
  * A spatial velocity V_s = [v_s; w] with v_s = pdot - w x p.
  * Homogeneous transforms are 4x4 numpy arrays.
"""
from .se3 import (  # noqa: F401
    hat, vee, exp_so3, log_so3, exp_se3, log_se3, inverse_se3, adjoint,
    make_g, rotation_angle, rotation_error_angle,
    quat_to_rot, rot_to_quat, rotation_taking_z_to, project_to_so3,
)
from .robot import (  # noqa: F401
    UR7E_TWISTS, UR7E_JOINT_NAMES, prod_exp, spatial_jacobian, dls_inverse,
    order_joint_state,
)
from .profiles import min_jerk, min_jerk_rate  # noqa: F401
