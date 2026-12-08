#!/bin/bash
# Can the ZED on this car hide the floor from its tracking only (region of interest)?  Run ON THE CAR, ZED running:
#   bash $(ros2 pkg prefix sar_mission)/share/sar_mission/scripts/zed_roi_check.sh
# Needs ZED SDK >= 3.8 (Camera::setRegionOfInterest) and a zed wrapper with region_of_interest.apply_to_* switches,
# so the mask can leave the depth alone (the floor fit and obstacle checks need the floor's depth).
source ~/tour/env.sh 2>/dev/null
NODE=${1:-/zed/zed_node}

V=$(grep -rhE '#define ZED_SDK_(MAJOR|MINOR|PATCH)_VERSION' /usr/local/zed/include/sl/ 2>/dev/null | awk '{print $3}' | head -3 | paste -sd.)
echo "ZED SDK:      ${V:-not found under /usr/local/zed/include}"
PX=$(ros2 pkg prefix zed_wrapper 2>/dev/null)/share/zed_wrapper/package.xml
echo "zed_wrapper:  $(grep -oE '<version>[^<]+' "$PX" 2>/dev/null | sed 's/<version>//' || echo '?')"

PARAMS=$(ros2 param list "$NODE" 2>/dev/null)
[ -n "$PARAMS" ] || { echo "no parameters from $NODE: start the ZED first"; exit 1; }
echo "ROI parameters on $NODE:"
echo "$PARAMS" | grep -iE 'roi|region' | sed 's/^/  /'
echo "ROI services:"
ros2 service list 2>/dev/null | grep -iE 'roi' | sed 's/^/  /'

MAJ=${V%%.*}; REST=${V#*.}; MIN=${REST%%.*}
if [ -z "$V" ] || [ "$MAJ" -lt 3 ] || { [ "$MAJ" -eq 3 ] && [ "$MIN" -lt 8 ]; }; then
    echo "VERDICT: SDK older than 3.8 (or unknown): no region of interest. Keep zed_mapping.yaml."
elif echo "$PARAMS" | grep -q 'apply_to_depth'; then
    echo "VERDICT: supported, depth can stay whole. Restart the ZED with config/zed_mapping_roi.yaml, then check:"
    echo "  ros2 param get $NODE region_of_interest.manual_polygon     (should be the top-70 % box)"
    echo "  ros2 run sar_mission tape_test --depth-check              (same % as without the ROI)"
    echo "and compare tape_test --label noroi / --label roi."
elif echo "$PARAMS" | grep -qiE 'region_of_interest'; then
    echo "VERDICT: only the old single setting (general.region_of_interest). It most likely masks the depth too,"
    echo "which would blind the floor fit and obstacle checks near the car. Don't use it for runs; tell Claude."
else
    echo "VERDICT: the SDK has it, but this zed_wrapper doesn't expose it. Updating the wrapper is a bigger job: tell Claude."
fi
