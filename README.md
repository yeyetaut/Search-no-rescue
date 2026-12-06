# Search and Rescue course challenge

ROS 2 (Foxy) package for an autonomous RC car (ZED2 camera, Jetson). In 20 minutes it searches a
20 × 20 m arena, classifies the target posters (SAFE / INJURED / HOSTAGE / THREAT) with their locations,
avoids obstacles, reads the exit star colour and drives out through that exit.

- [`sar_mission/`](sar_mission/): the package. Build, run and design notes are in its [README](sar_mission/README.md)
- [`PLAN.md`](PLAN.md): approach, open questions and the test sequence on the car

Tests (no ROS needed): `cd sar_mission && python3 -m pytest test`

- [`detection_training/`](detection_training/): offline poster annotation, YOLO training and baseline inference. Includes the [v2 checkpoint and model card](detection_training/models/poster_v2/MODEL_CARD.md), results and inference instructions. This checkpoint still needs live-car validation.
