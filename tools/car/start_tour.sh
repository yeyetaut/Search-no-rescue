source /opt/ros/foxy/setup.bash; source ~/ros2_ws/install/setup.bash; source ~/tour/env.sh
# Short tour (10 Dec): drive the vantage points of one tour in ~/maps/short_tours.yaml, then stop.
# Same set-up as start_goto.sh (A* around map obstacles, AMCL pose, loc_viz on), but with the tour as custom_route.
# The yaml is in the court-corner frame (x 0..6.38, y 0..9.72); this shifts it to the arena-centred map frame.
# Headings in the yaml: after each vantage point the car turns to face it (custom_route_headings), then dwells DWELL s
#   (default 1.5) still. Env HEADINGS=0 = drive to x, y only (as before 10 Dec ~13:00). Time-budget exit is pushed out.
# Args: [tour colour = green] [start zone = green] [start_yaw_deg = 999 = facing the court centre, as start_run.sh]
#   (10 Dec: starting along the wall made the car reverse/turn 7 times in 22 s.) Env START_X / START_Y as start_run.sh.
# Env EXIT=1 (default): after the last step drive to the exit zone (the exit sign's colour; none seen: the nearest
#   other zone, or env EXIT_COLOR), then MISSION DONE. EXIT=0 = stop where the route ends (as before 10 Dec ~15:00).
# Env SEARCH_LIMIT / EXIT_DEADLINE / EXIT_DECISION / HARD_STOP / TIME_AVAILABLE / ROUTE_DONE_FORCE: the time budget.
#   Defaults = test tours (no time-based exit, hard stop 900 s). The scored run uses start_scored.sh, which sets the
#   competition values and calls this script.
# STOP: bash ~/premap/stop_car.sh FIRST (the mission node ignores SIGINT and keeps driving), then kill -TERM -<pgid>
#   (setsid process group), never single nodes. 10 Dec tour_150912: a SIGINT to the group stopped only map_server,
#   AMCL and the lifecycle manager; the mission drove on and AMCL was revived off the court (7.4 m pose jump).
TOUR=${1:-green}; ZONE=${2:-green}; YAW=${3:-999.0}
Y=$HOME/maps/tour_params.yaml
# Env TOUR_FILE = another yaml. A file with nodes: + route: (step list: node, heading; e.g. route_yellow.yaml, 10 Dec)
#   is driven step by step with each step's own heading, and the tour argument is ignored. A file whose tours have
#   A file with top-level step lists (trimmed_routes.yaml: yellow_short, red_robust, ...) drives that list's steps;
#   steps with tol < 60 ('must see') turn to their heading and dwell, the rest are pass-through. A file whose tours have
#   stops: (smooth_tours.yaml) follows that tour's planned path (forwards + reversing legs, pure pursuit), stopping at
#   its stops; env PATH_FOLLOW=0 = drive to the stops with A* instead (no reversing legs).
OUT=$(python3 - "$TOUR" "${TOUR_FILE:-$HOME/maps/short_tours.yaml}" <<'EOP'
import math, os, sys, yaml
t = yaml.safe_load(open(sys.argv[2]))
cpath = '0.0'
if isinstance(t.get(sys.argv[1]), list):   # trimmed_routes.yaml: <colour>_short / _robust step lists
    # tol >= 60 = pass-through (no turn / dwell); tighter = a 'must see' step: turn to its heading and dwell
    pts = [(s, s['heading'] if float(s.get('tol', 0)) < 60 else 999.0) for s in t[sys.argv[1]]]
elif 'route' in t:
    pts = [(t['nodes'][s['node']], s.get('heading', 999.0)) for s in t['route']]
elif isinstance(t['tours'][sys.argv[1]], dict):   # smooth_tours.yaml: stops with headings (+ its path, see below)
    tour = t['tours'][sys.argv[1]]
    pts = [(s, s.get('heading', 999.0)) for s in tour['stops']]
    if os.environ.get('PATH_FOLLOW', '1') != '0' and tour.get('path'):
        path = tour['path']
        idx, k = [], 0
        for s in tour['stops']:   # the stop's point on the path: path_index if given, else the next nearest one
            if 'path_index' in s:
                k = int(s['path_index'])
            else:
                k = min(range(k, len(path)), key=lambda j: math.hypot(path[j][0] - s['x'], path[j][1] - s['y']))
            idx.append(k)
        cpath = ', '.join(f"{q[0] - 3.19:.3f}, {q[1] - 4.86:.3f}, {float(q[2]):.1f}, {1.0 if j in idx else 0.0:.1f}"
                          for j, q in enumerate(path))
else:
    vp = t['vantage_points']
    pts = [(vp[n], vp[n].get('heading', 999.0)) for n in t['tours'][sys.argv[1]]]
print(', '.join(f"{p['x'] - 3.19:.3f}, {p['y'] - 4.86:.3f}" for p, _ in pts))
print(', '.join(f"{float(h):.1f}" for _, h in pts))
print(cpath)
EOP
) || exit 1
ROUTE=$(echo "$OUT" | sed -n 1p); HEADS=$(echo "$OUT" | sed -n 2p); CPATH=$(echo "$OUT" | sed -n 3p)
[ "${HEADINGS:-1}" = 0 ] && HEADS=999.0
DWELL=${DWELL:-1.5}
mkdir -p ~/maps/logs_$(date +%Y%m%d)
echo "tour $TOUR from $ZONE yaw $YAW: [$ROUTE] headings [$HEADS] dwell $DWELL s, exit after: ${EXIT:-1} ${EXIT_COLOR:-}"
[ "$CPATH" != 0.0 ] && echo "following the planned path: $(echo "$CPATH" | tr ',' '\n' | wc -l | awk '{print int($1/4)}') points (PATH_FOLLOW=0 = stops only)"
cat > $Y <<EOT
sar_mission:
  ros__parameters:
    perception_in_wait: true
    detector: yolo
    yolo_model: /home/nvidia/models/poster_v5_fp16_960.engine
    custom_route: [$ROUTE]
    custom_route_headings: [$HEADS]
    custom_path: [$CPATH]
    waypoint_dwell_s: $DWELL
    stop_after_route: true
    exit_after_route: $([ "${EXIT:-1}" = 0 ] && echo false || echo true)
    fallback_exit_color: '${EXIT_COLOR:-}'
    extra_search: false
    waypoint_radius: 0.5
    waypoint_timeout: 90.0
    amcl_reset_from_ekf: true     # 10 Dec 16:20 (user OK): re-seed a wrong AMCL from the sure EKF (r14yellow_161212)
    amcl_reset_inside_obstacle: true
    impact_min_jolt: 9.0
    search_time_limit: ${SEARCH_LIMIT:-5000.0}
    exit_deadline: ${EXIT_DEADLINE:-5000.0}
    exit_decision_time: ${EXIT_DECISION:-5000.0}
    mission_time_limit: ${HARD_STOP:-900.0}
    time_available: ${TIME_AVAILABLE:-600.0}
    route_done_force_exit: ${ROUTE_DONE_FORCE:-true}
    sign_votes_needed: ${SIGN_VOTES:-5}
EOT
exec ros2 launch sar_mission png_map.launch.py drive:=true rviz:=false map:=$HOME/maps/court_ply.yaml camera_height:=0.147 start_zone:=$ZONE start_yaw_deg:=$YAW start_x:=${START_X:-999.0} start_y:=${START_Y:-999.0} zone_fix:=fuse params_file:=$Y viz:=true
