
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_sparkx = get_package_share_directory('sparkx_rescue')
    pkg_slam = get_package_share_directory('slam_toolbox')
    pkg_nav2 = get_package_share_directory('nav2_bringup')

    default_slam_params = os.path.join(pkg_slam, 'config', 'mapper_params_online_async.yaml')
    default_nav2_params = os.path.join(pkg_nav2, 'params', 'nav2_params.yaml')

    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    mock_organizer = LaunchConfiguration('mock_organizer', default='true')
    auto_start = LaunchConfiguration('auto_start', default='false')
    enable_virtual_sensors = LaunchConfiguration('enable_virtual_sensors', default='true')
    nav2_params_file = LaunchConfiguration('nav2_params_file', default=default_nav2_params)

    declare_sim_time = DeclareLaunchArgument('use_sim_time', default_value='true')
    declare_mock = DeclareLaunchArgument('mock_organizer', default_value='true')
    declare_auto_start = DeclareLaunchArgument('auto_start', default_value='false')
    declare_virtual_sensors = DeclareLaunchArgument('enable_virtual_sensors', default_value='true')
    declare_nav2_params = DeclareLaunchArgument('nav2_params_file', default_value=default_nav2_params)

    explore_params = os.path.join(pkg_sparkx, 'config', 'explore_params.yaml')

    slam_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_slam, 'launch', 'online_async_launch.py')
        ),
        launch_arguments={
            'use_sim_time': use_sim_time,
        }.items(),
    )

    nav2_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_nav2, 'launch', 'navigation_launch.py')
        ),
        launch_arguments={
            'use_sim_time': use_sim_time,
            'params_file': nav2_params_file,
        }.items(),
    )

    explore_node = TimerAction(
        period=11.0,
        actions=[
            Node(
                package='explore_lite',
                executable='explore',
                name='explore_node',
                output='screen',
                parameters=[explore_params, {'use_sim_time': True}],
                remappings=[('/tf', 'tf'), ('/tf_static', 'tf_static')],
            )
        ],
    )

    perception_node = TimerAction(
        period=7.0,
        actions=[
            Node(
                package='sparkx_rescue',
                executable='perception_node',
                name='perception_node',
                output='screen',
                parameters=[{'use_sim_time': True}],
            )
        ],
    )

    ml_nav_node = TimerAction(
        period=7.0,
        actions=[
            Node(
                package='sparkx_rescue',
                executable='ml_navigator_node',
                name='ml_navigator_node',
                output='screen',
                parameters=[{'use_sim_time': True}],
            )
        ],
    )

    mock_org_node = TimerAction(
        period=3.0,
        actions=[
            Node(
                package='sparkx_rescue',
                executable='mock_organizer_node',
                name='mock_organizer_node',
                output='screen',
                condition=IfCondition(mock_organizer),
                parameters=[{'use_sim_time': True}],
            )
        ],
    )

    virtual_sensors_node = TimerAction(
        period=6.0,
        actions=[
            Node(
                package='sparkx_rescue',
                executable='virtual_sensors_node',
                name='virtual_sensors_node',
                output='screen',
                condition=IfCondition(enable_virtual_sensors),
                parameters=[{'use_sim_time': True}],
            )
        ],
    )

    sensor_fusion_node = TimerAction(
        period=7.5,
        actions=[
            Node(
                package='sparkx_rescue',
                executable='sensor_fusion_node',
                name='sensor_fusion_node',
                output='screen',
                condition=IfCondition(enable_virtual_sensors),
                parameters=[{'use_sim_time': True}],
            )
        ],
    )

    mission_node = TimerAction(
        period=9.0,
        actions=[
            Node(
                package='sparkx_rescue',
                executable='mission_controller',
                name='mission_controller',
                output='screen',
                parameters=[{
                    'use_sim_time': True,
                    'auto_start': ParameterValue(auto_start, value_type=bool),
                }],
            )
        ],
    )

    dashboard_node = TimerAction(
        period=4.0,
        actions=[
            Node(
                package='sparkx_rescue',
                executable='web_dashboard',
                name='web_dashboard',
                output='screen',
                parameters=[{'use_sim_time': True, 'port': 8080}],
            )
        ],
    )

    return LaunchDescription([
        declare_sim_time,
        declare_mock,
        declare_auto_start,
        declare_virtual_sensors,
        declare_nav2_params,
        slam_launch,
        nav2_launch,
        explore_node,
        perception_node,
        ml_nav_node,
        virtual_sensors_node,
        sensor_fusion_node,
        mock_org_node,
        mission_node,
        dashboard_node,
    ])
