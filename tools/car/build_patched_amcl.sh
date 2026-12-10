#!/bin/bash
# Patched nav2_amcl (10 Dec 2026), on the car. Foxy's AMCL 0.4.7 aborts in pf_update_resample
# ("Assertion `i < set_a->sample_count' failed") when the particle weights don't add up to a finite total (yellow run,
# 10 Dec). The patch (nav2_amcl_pf_fix.patch, src/pf/pf.c only) uses equal weights / the last sample instead.
#
# Expects the 0.4.7 source with the patch applied at ~/ros2_ws/src/nav2_amcl (copied from the laptop). Builds only
# that package into ~/ros2_ws/install, which the run scripts source after /opt/ros/foxy, so it replaces the system
# AMCL. Undo: rm -rf ~/ros2_ws/src/nav2_amcl ~/ros2_ws/build/nav2_amcl ~/ros2_ws/install/nav2_amcl
set -e
source /opt/ros/foxy/setup.bash
cd ~/ros2_ws
grep -q "SAR patch" src/nav2_amcl/src/pf/pf.c || { echo "src/nav2_amcl/src/pf/pf.c is not the patched one"; exit 1; }
MAKEFLAGS=-j2 colcon build --packages-select nav2_amcl --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=OFF
source install/setup.bash
source ~/ros2_ws/install/setup.bash
BIN="$(ros2 pkg prefix nav2_amcl)/lib/nav2_amcl/amcl"
echo "amcl now resolves to: $BIN"
LIB=$(ldd "$BIN" | awk '/libpf_lib/ {print $3}')
echo "it loads the particle filter from: $LIB"
echo "patch strings in that library: $(strings "$LIB" | grep -c 'amcl pf patch') (want 1)"
