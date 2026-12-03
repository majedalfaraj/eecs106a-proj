"""Lets `python3 -m pytest -q test` (run from src/rocket_catcher) import the package without a ROS build.
Tests import only the pure-Python modules (kinematics, perception_core, estimator, grasp_reference,
readiness, fsm), never rclpy."""
import os
import sys

PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)
