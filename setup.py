import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'sparkx_rescue'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.world')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'models'), glob('models/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='SparkX U1 Team',
    maintainer_email='team@sparkx-u1.local',
    description='SparkX U1 Autonomous Disaster Response and Rescue Robot',
    license='MIT',
    entry_points={
        'console_scripts': [
            'perception_node = sparkx_rescue.perception_node:main',
            'ml_navigator_node = sparkx_rescue.ml_navigator_node:main',
            'mission_controller = sparkx_rescue.mission_controller:main',
            'mock_organizer_node = sparkx_rescue.mock_organizer_node:main',
            'web_dashboard = sparkx_rescue.web_dashboard:main',
            'virtual_sensors_node = sparkx_rescue.virtual_sensors_node:main',
            'sensor_fusion_node = sparkx_rescue.sensor_fusion_node:main',
        ],
    },
)
