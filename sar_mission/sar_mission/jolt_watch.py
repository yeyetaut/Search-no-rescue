"""Measure the IMU jolt that tells a real impact from a stall (sets impact_min_jolt in mission.yaml).

  ros2 run sar_mission jolt_watch
Drive with the controller (the mission must NOT be running) and read the peaks it prints every 0.5 s:
  1. drive normally on open floor, turn, stop hard, go over the court lines: the biggest peak = "driving"
  2. at walking pace, nudge the front into a cardboard box: the peak = "bump"
Set impact_min_jolt about halfway between the two. If "bump" isn't clearly above "driving", the jolt can't tell
them apart: set impact_detect false instead. Ctrl-C prints the biggest peak.
Uses the same JoltMeter as the mission's impact check.
"""

import time


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu

    from sar_mission.avoidance import JoltMeter

    rclpy.init()
    node = Node('jolt_watch')
    meter = JoltMeter()
    best = {'max': 0.0}

    def on_imu(m):
        a = m.linear_acceleration
        meter.add(time.monotonic(), a.x, a.y, a.z)

    def report():
        p = meter.peak(time.monotonic(), 0.5)
        if p is None:
            print('no IMU data yet (is the ZED running?)', flush=True)
            return
        best['max'] = max(best['max'], p)
        bar = '#' * min(60, int(p * 6))
        print(f'peak {p:5.2f} m/s^2  {bar}', flush=True)

    node.create_subscription(Imu, '/zed/zed_node/imu/data', on_imu, qos_profile_sensor_data)
    node.create_timer(0.5, report)
    print('Watching the ZED IMU jolt. Ctrl-C to stop.', flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    print(f'\nbiggest peak: {best["max"]:.2f} m/s^2')
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
