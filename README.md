# Search and Rescue course challenge

ROS 2 (Foxy) code for an autonomous 1/10 RC car (ZED2 stereo camera, Jetson, no LiDAR, no wheel encoders).
Rules (v2 scoring sheet, 27 Nov 2026): a 7 × 10 m squash court with four 1.5 m corner zones, 3–5 obstacles and
12 standee targets placed on the day. In at most 10 minutes the car finds the targets, classifies them
(SAFE / INJURED / HOSTAGE / THREAT) with their positions, reads the exit star colour and drives into that zone.
Full time points for an exit within 5 minutes.

**Start here (9 Dec 2026):** [`docs/handover-2026-12-09/`](docs/handover-2026-12-09/README.md): where things
stand, how to run the car, today's test results; open work in [`TODO.md`](TODO.md).
Older checklist: [`docs/next-car-session/`](docs/next-car-session/README.md).
How to build and run is in [`sar_mission/README.md`](sar_mission/README.md).

| Folder | What |
|---|---|
| [`sar_mission/`](sar_mission/) | **the ROS 2 package** that runs on the car: mission node, perception, planning, pose EKF, and the test tools run on the car. Tests: `cd sar_mission && python3 -m pytest test` (no ROS needed) |
| [`tools/`](tools/) | helper scripts outside the package (laptop and car): live map viewer, map repair and drawing |
| [`docs/`](docs/) | write-ups of each car session, newest first in its [index](docs/README.md), with that day's logs and one-off scripts |
| [`detection_training/`](detection_training/) | offline YOLO poster detector training (PR #6); not wired into the ROS mission |
| [`PLAN.md`](PLAN.md) | approach, open questions, test sequence |

Not in Git (large or restricted): `maps/` (RTAB-Map databases, about 720 MB each; the current map lives on the car in
`~/maps/`), `targets/` (full-size poster originals; downscaled copies are in `sar_mission/targets/`), and the
course PDFs.
