# Lab style (lab5/src/planning/setup.py): launch/ and config/ installed to share/, one entry point per
# node, with the lab executable names (tf, process_pointcloud, hsv_tuner, planning_scene_obstacles, main).
from setuptools import find_packages, setup
from glob import glob

package_name = 'rocket_catcher'

setup(
    name=package_name,
    version='0.5.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (('share/' + package_name + '/launch'), glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml') + glob('config/*.rviz')),
        ('share/' + package_name + '/config/rockets', glob('config/rockets/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ee106a-team',
    maintainer_email='ee106a-team@todo.todo',
    description='EECS C106A rocket catcher v5',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'main = rocket_catcher.main:main',
            'main_v4 = rocket_catcher.main_v4:main',
            'score_predictors = rocket_catcher.score_predictors:main',
            'tf = rocket_catcher.static_tf_transform:main',
            'process_pointcloud = rocket_catcher.process_pointcloud:main',
            'hsv_tuner = rocket_catcher.hsv_tuner:main',
            'planning_scene_obstacles = rocket_catcher.planning_scene_obstacles:main',
            'fake_rocket = rocket_catcher.fake_rocket:main',
            'analyze_run = rocket_catcher.run_analysis:main',
            'calibrate_tripod = rocket_catcher.calibrate_tripod:main',
            'pose = rocket_catcher.poses:main',
        ],
    },
)
