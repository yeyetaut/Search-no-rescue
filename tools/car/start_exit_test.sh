# EXIT DOCK TEST (11 Dec 2026, warm-up only, needs "go"): start in a zone, drive to M1 (or M2), then dock in the
# given exit zone: staging point 1.2 m out from the mat, turn to face it, straight in; MISSION DONE when the whole car
# is 8 cm inside and the camera within 15 cm of the mat centre. Star votes are off (the exit is the one given).
#   start_exit_test.sh <start zone> <exit colour> [yaw_deg = 999] [via = m1 | m2]
# Check: does every wheel end on the mat? Log lines: 'Exit dock: straight in', 'heading: facing', 'MISSION DONE'.
ZONE=${1:?start zone}; EXITC=${2:?exit colour}; YAW=${3:-999.0}; VIA=${4:-m1}
export TOUR_FILE=$HOME/maps/exit_test.yaml EXIT_COLOR=$EXITC SIGN_VOTES=1000 HEADINGS=0 DWELL=0 EXIT=1
exec bash $HOME/maps/start_tour.sh "$VIA" "$ZONE" "$YAW"
