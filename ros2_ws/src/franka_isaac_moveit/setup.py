from glob import glob

from setuptools import find_packages, setup

package_name = 'franka_isaac_moveit'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml') + glob('config/*.xacro')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Oytun Onal',
    maintainer_email='7439893+OytunOnal@users.noreply.github.com',
    description='MoveIt 2 for a Franka arm simulated in Isaac Sim, checked against ground truth',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'check_kinematics = franka_isaac_moveit.check_kinematics:main',
            'cube_finder = franka_isaac_moveit.cube_finder:main',
            'agent_robot = franka_isaac_moveit.agent_robot:main',
            'agent_chat = franka_isaac_moveit.agent_chat:main',
            'cubes = franka_isaac_moveit.cubes:main',
            'pick_place = franka_isaac_moveit.pick_place:main',
        ],
    },
)
