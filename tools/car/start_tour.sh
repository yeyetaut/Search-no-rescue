source /opt/ros/foxy/setup.bash; source ~/ros2_ws/install/setup.bash; source ~/tour/env.sh
# Short tour (10 Dec): drive the vantage points of one tour in ~/maps/short_tours.yaml, then stop.
# Same set-up as start_goto.sh (A* around map obstacles, AMCL pose, loc_viz on), but with the tour as custom_route.
# The yaml is in the court-corner frame (x 0..6.38, y 0..9.72); this shifts it to the arena-centred map frame.
# Headings in the yaml: after each vantage point the car turns to face it (custom_route_headings), then dwells DWELL s
#   (default 1.5) still. Env HEADINGS=0 = drive to x, y only (as before 10 Dec ~13:00). Time-budget exit is pushed out.
# Args: [tour colour = green] [start zone = green] [start_yaw_deg = 999 = facing the court centre, as start_run.sh]
#   (10 Dec: starting along the wall made the car reverse/turn 7 times in 22 s.) Env START_X / START_Y as start_run.sh.
# STOP with the whole launch: kill -INT -<pgid> (setsid process group), never single nodes.
TOUR=${1:-green}; ZONE=${2:-green}; YAW=${3:-999.0}
Y=$HOME/maps/tour_params.yaml
OUT=$(python3 - "$TOUR" <<'EOP'
import sys, yaml
t = yaml.safe_load(open('/home/nvidia/maps/short_tours.yaml'))
vp = t['vantage_points']
names = t['tours'][sys.argv[1]]
print(', '.join(f"{vp[n]['x'] - 3.19:.3f}, {vp[n]['y'] - 4.86:.3f}" for n in names))
print(', '.join(f"{float(vp[n].get('heading', 999.0)):.1f}" for n in names))
EOP
) || exit 1
ROUTE=$(echo "$OUT" | sed -n 1p); HEADS=$(echo "$OUT" | sed -n 2p)
[ "${HEADINGS:-1}" = 0 ] && HEADS=999.0
DWELL=${DWELL:-1.5}
mkdir -p ~/maps/logs_$(date +%Y%m%d)
echo "tour $TOUR from $ZONE yaw $YAW: [$ROUTE] headings [$HEADS] dwell $DWELL s"
cat > $Y <<EOT
sar_mission:
  ros__parameters:
    perception_in_wait: true
    detector: yolo
    yolo_model: /home/nvidia/models/poster_v5_fp16_960.engine
    custom_route: [$ROUTE]
    custom_route_headings: [$HEADS]
    waypoint_dwell_s: $DWELL
    stop_after_route: true
    extra_search: false
    waypoint_radius: 0.5
    waypoint_timeout: 90.0
    amcl_reset_from_ekf: false
    amcl_reset_inside_obstacle: true
    impact_min_jolt: 9.0
    search_time_limit: 5000.0
    exit_deadline: 5000.0
    exit_decision_time: 5000.0
    mission_time_limit: 900.0
EOT
exec ros2 launch sar_mission png_map.launch.py drive:=true rviz:=false map:=$HOME/maps/court_ply.yaml camera_height:=0.147 start_zone:=$ZONE start_yaw_deg:=$YAW start_x:=${START_X:-999.0} start_y:=${START_Y:-999.0} zone_fix:=fuse params_file:=$Y viz:=true
