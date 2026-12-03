from setuptools import find_packages, setup

package_name = 'catcher_kinematics'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools', 'numpy'],
    zip_safe=True,
    maintainer='Majed Alfaraj',
    maintainer_email='malfaraj@berkeley.edu',
    description='Plain-Python kinematics (PoE, spatial Jacobian, SE(3)) for the Rocket Catcher.',
    license='MIT',
    tests_require=['pytest'],
)
