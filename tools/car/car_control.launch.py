from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import SetEnvironmentVariable

def generate_launch_description():
	return LaunchDescription([

		#unset ROS_DOMAIN_ID
		SetEnvironmentVariable(name='ROS_DOMAIN_ID', value=''),

		#Joy node
		Node(
			package='joy',
            executable='joy_node',
			name='joy_node',
			output='screen',
			parameters=[{'use_sim_time': False}
			]),


		#Car control node
		Node(
			package='car_control',
			executable='car_control_test',
			name='car_control_node',
			output='screen',
			parameters=[{'steer_center': 92,   # tuned 2 Dec: 97 curves left ~14 deg/m
			             # speed PID tuned 3 Dec: 104 stalls from a stop, so keep 104..105 and a soft kp
			             'speed_pid_enabled': True, 'speed_kp': 2.0, 'speed_ki': 1.0,
			             'throttle_ff': 104.0, 'throttle_min': 104, 'throttle_max': 105,
			             # reverse PID (3 Dec): 97 slow .. 95 fast, open-loop 96 until moving
			             'rev_speed_kp': 2.0, 'rev_speed_ki': 1.0, 'rev_throttle_ff': 95.0, 'rev_throttle_slow': 96, 'rev_throttle_fast': 95}],
			# remappings=[('/camera/odom', '/zed/zed_node/odom')]
		
			)

		])