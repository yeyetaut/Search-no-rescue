"""Camera check before mapping (car standing still): depth rate, tilt and height of the ZED above the floor.

The tilt comes from the ZED IMU (gravity), not from fitting the floor: the shiny court gives depth on only about
a fifth of the lower image (4 Dec), so plane fits fail or come out several degrees off. The height is the median
height of the floor points that the depth does give, measured along gravity.

Prints the results, then `CAMERA_HEIGHT=<m>` on the last line (manual_map.sh passes it to RTAB-Map, which uses
it to tell floor from obstacles). Exit code 0 = good, 1 = something to fix first (printed).
"""

import math
import sys
import time
from typing import List, Optional

import numpy as np

from sar_mission.depth_scan import FloorPlane, floor_from_gravity

NOMINAL_HEIGHT = 0.15        # m, measured by hand 2 Dec; IMU + depth 0.141-0.158 on 4 Dec


def judge(depth_hz: float, acc: np.ndarray, plane: Optional[FloorPlane], height_from_depth: bool,
          min_hz: float = 8.0, height_range=(0.10, 0.22)) -> List[str]:
    """What's wrong, in words a teammate can act on. Empty = good to map."""
    problems = []
    if depth_hz < min_hz:
        problems.append(f'depth only {depth_hz:.1f} Hz (want >= {min_hz:.0f}): is the ZED running with '
                        f'config/zed_mapping.yaml? Is something else using the CPU?')
    if len(acc) < 20:
        problems.append('no IMU data from the ZED')
    else:
        g = acc.mean(axis=0)
        if not 8.8 < np.linalg.norm(g) < 10.8 or acc.std(axis=0).max() > 0.3:
            problems.append('the car was moving or being touched: keep it still and run the check again')
    if plane is None and len(acc) >= 20:
        problems.append('camera tilted more than 15 deg: check the mount')
    if plane is not None:
        if not height_from_depth:
            problems.append(f'not enough floor depth in view to measure the height (using {plane.height:.2f} m): '
                            f'face open floor and run again')
        elif not height_range[0] <= plane.height <= height_range[1]:
            problems.append(f'camera height {plane.height:.3f} m is outside {height_range[0]}-{height_range[1]} m: '
                            f'check the mount, or that the car stands on the floor')
    return problems


def describe(plane: FloorPlane) -> str:
    return (f'camera {plane.height:.3f} m above the floor, pitch {plane.pitch_down_deg:+.1f} deg (+ = down), '
            f'roll {plane.roll_deg:+.1f} deg')


def main(argv=None):
    import rclpy
    from rclpy.duration import Duration
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image, Imu
    from tf2_ros import Buffer, TransformListener

    from sar_mission.mission_node import quat_to_matrix

    secs = 4.0
    rclpy.init(args=argv)
    node = Node('camera_check')
    tf_buffer = Buffer()
    _tf_listener = TransformListener(tf_buffer, node)  # noqa: F841 - must stay alive
    acc, depth_t = [], []
    state = {'depth': None, 'K': None, 'depth_frame': None, 'imu_frame': None}

    def on_imu(m):
        acc.append((m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z))
        state['imu_frame'] = m.header.frame_id

    def on_depth(m):
        depth_t.append(time.monotonic())
        state['depth'] = np.frombuffer(m.data, np.float32).reshape(m.height, m.step // 4)[:, :m.width]
        state['depth_frame'] = m.header.frame_id

    def on_info(m):
        state['K'] = m.k if hasattr(m, 'k') else m.K

    node.create_subscription(Imu, '/zed/zed_node/imu/data', on_imu, qos_profile_sensor_data)
    node.create_subscription(Image, '/zed/zed_node/depth/depth_registered', on_depth, qos_profile_sensor_data)
    node.create_subscription(CameraInfo, '/zed/zed_node/depth/camera_info', on_info, qos_profile_sensor_data)

    print(f'Camera check: keep the car still for {secs:.0f} s ...', flush=True)
    start = time.monotonic()
    while time.monotonic() - start < secs + 1.0:
        rclpy.spin_once(node, timeout_sec=0.05)
    recent = [t for t in depth_t if t > start + 1.0]        # skip the first second (discovery)
    depth_hz = len(recent) / secs
    a = np.array(acc[-200:]) if acc else np.zeros((0, 3))

    plane, from_depth = None, False
    if len(a) >= 20 and state['imu_frame'] and state['depth_frame']:
        try:
            tf = tf_buffer.lookup_transform(state['depth_frame'], state['imu_frame'], Time(), Duration(seconds=1.0))
            up = quat_to_matrix(tf.transform.rotation) @ a.mean(axis=0)
            if state['depth'] is not None and state['K'] is not None:
                K = state['K']
                plane = floor_from_gravity(up, NOMINAL_HEIGHT, state['depth'], K[0], K[4], K[2], K[5])
            else:
                plane = floor_from_gravity(up, NOMINAL_HEIGHT)
            from_depth = plane is not None and plane.height != NOMINAL_HEIGHT
        except Exception as e:  # noqa: BLE001
            print(f'No TF from {state["imu_frame"]} to {state["depth_frame"]}: {e}')

    print(f'Depth: {depth_hz:.1f} Hz')
    if plane is not None:
        print('Floor: ' + describe(plane))
    problems = judge(depth_hz, a, plane, from_depth)
    for p in problems:
        print('PROBLEM: ' + p)
    print('Camera check ' + ('OK' if not problems else 'FAILED'))
    height = plane.height if plane is not None and from_depth else NOMINAL_HEIGHT
    print(f'CAMERA_HEIGHT={height:.3f}')
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
