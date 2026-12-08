"""Give the odometry links of an RTAB-Map database a realistic uncertainty, so loop closures can correct the map.

    python3 fix_odom_covariance.py <copy_of_map.db> [linear_std_m] [angular_std_rad]      (defaults 0.03 0.035)

Why (7 Dec 2026): the ZED odometry arrives with a covariance of about 0.2 mm / 0.1 mrad per step, which is far too
confident: on this court it under-measures distance by up to 20 %. RTAB-Map then rejected every real revisit
("maximum graph error ratio of 31 ... RGBD/OptimizeMaxError is 3"), even for 2 cm corrections, and if a closure were
accepted the stiff odometry links would barely bend. Run this on a COPY, then:

    rtabmap-detectMoreLoopClosures --uinfo -r 2.5 -a 45 -i 3 <copy_of_map.db>

With 3 cm / 2 deg per step this added 253 loop closures (98 rejected); with 1 cm it rejected 383.
Only odometry links are changed: Link type 0 (neighbour) and 6 (neighbour merged, written when nodes are merged
while the car stands still). Information matrix = diag(1/std^2).
"""
import sqlite3
import sys

import numpy as np


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    db = sys.argv[1]
    lin = float(sys.argv[2]) if len(sys.argv) > 2 else 0.03
    ang = float(sys.argv[3]) if len(sys.argv) > 3 else 0.035
    info = np.diag([1 / lin ** 2] * 3 + [1 / ang ** 2] * 3).astype(np.float64).tobytes()
    c = sqlite3.connect(db)
    old = c.execute('select information_matrix from Link where type in (0, 6) limit 1').fetchone()
    if old:
        d = np.diag(np.frombuffer(old[0], np.float64).reshape(6, 6))
        print('before: std', np.round(np.sqrt(1 / d), 5))
    n = c.execute('update Link set information_matrix=? where type in (0, 6)', (info,)).rowcount
    c.commit()
    print(f'{n} odometry links set to std {lin} m / {ang} rad')


if __name__ == '__main__':
    main()
