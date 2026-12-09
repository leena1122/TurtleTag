import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'tag_game'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ee106a-aee',
    maintainer_email='leena.shafi22@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'game_node = tag_game.game_node:main',
            'mock_range = tag_game.mock_range_publisher:main',
            'actuation_node = tag_game.actuation_node:main',
            'path_planning_node = tag_game.path_planning_node:main',
            'sense_opponent = tag_game.sense_opponent:main',
            'sense_camera = tag_game.sense_camera:main',
            'human_teleop = tag_game.human_teleop:main'
        ],
    },
)
