import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'rocket_catcher'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'config', 'rockets'), glob('config/rockets/*.yaml')),
    ],
    install_requires=['setuptools', 'numpy', 'pyyaml'],
    zip_safe=True,
    maintainer='Majed Alfaraj',
    maintainer_email='malfaraj@berkeley.edu',
    description='Rocket Catcher: UR7e tracks and clamps a foam rocket on a fishing line (EECS C106A final project).',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'static_frames = rocket_catcher.static_frames:main',
            'hsv_tuner = rocket_catcher.hsv_tuner:main',
            'rocket_detector = rocket_catcher.rocket_detector:main',
            'rocket_estimator = rocket_catcher.rocket_estimator:main',
            'grasp_reference = rocket_catcher.grasp_reference:main',
            'fake_rocket = rocket_catcher.fake_rocket:main',
            'readiness_monitor = rocket_catcher.readiness_monitor:main',
            'tracking_controller = rocket_catcher.tracking_controller:main',
            'safety_filter = rocket_catcher.safety_filter:main',
            'gripper_manager = rocket_catcher.gripper_manager:main',
            'catch_supervisor = rocket_catcher.catch_supervisor:main',
        ],
    },
)
