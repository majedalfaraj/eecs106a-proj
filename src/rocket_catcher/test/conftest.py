"""Lets `pytest src/rocket_catcher/test` run without a ROS build: puts the
catcher_kinematics and rocket_catcher source folders on sys.path.
Tests import only the *_core.py modules (no rclpy)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, '..', '..'))
for p in (os.path.join(SRC, 'catcher_kinematics'), os.path.join(SRC, 'rocket_catcher')):
    if p not in sys.path:
        sys.path.insert(0, p)
