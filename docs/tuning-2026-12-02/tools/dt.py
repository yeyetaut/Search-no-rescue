"""drive_test with a 1.0 s depth-staleness limit (instead of 0.5 s) for tuning on the loaded Jetson."""
import time, rclpy
from sar_mission import drive_test as D
STALE = 1.0
def safety_check(self):
    if not self.safety:
        return ""
    if self.clearance is None or time.monotonic() - self.clearance[1] > STALE:
        return "no depth"
    if self.clearance[0] < self.stop_dist:
        return f"OBSTACLE {self.clearance[0]:.2f} m ahead"
    return ""
D.DriveTest.safety_check = safety_check
if __name__ == "__main__":
    D.main()
