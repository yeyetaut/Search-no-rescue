# SCORED RUN (11 Dec 2026): today's tuned vantage-point tour (start_tour.sh, short_tours.yaml), then the exit drive,
# with the competition time limits (start_tour.sh alone has them off):
#   leave for the exit when t + exit drive time reaches 540 s (EXIT_DEADLINE), search limit 480 s, guess the exit
#   zone at 540 s if no star was seen (EXIT_DECISION), hard stop 590 s (HARD_STOP); clock = from when the car moves.
#   Route done with no exit star yet: look at the SAFE posters again / loop instead of guessing at once.
# Usage (only after the user's "go"):
#   start_scored.sh <zone> [yaw_deg = 999 facing the court centre] [tour = zone]
#   e.g. start_scored.sh yellow 90       (= the 10 Dec 12:50 9/9 run: yellow tour from yellow facing blue)
# Env: TIME_AVAILABLE=<s left in the 13-min session> after a restart; TOUR_FILE=<yaml> for another route file;
#   Don't set EXIT_COLOR in the scored run: the exit must come from the sign (a hand-given colour is hardcoding).
#   Stop: as start_tour.sh (stop_car.sh FIRST, then the pgid).
# DON'T relaunch anything after the scored run: each launch moves ~/sar_reports/answers.csv aside.
ZONE=${1:?start zone: green|blue|yellow|red}; YAW=${2:-999.0}; TOUR=${3:-$ZONE}
export SEARCH_LIMIT=${SEARCH_LIMIT:-480.0} EXIT_DEADLINE=${EXIT_DEADLINE:-540.0} EXIT_DECISION=${EXIT_DECISION:-540.0}
export HARD_STOP=${HARD_STOP:-590.0} TIME_AVAILABLE=${TIME_AVAILABLE:-600.0} ROUTE_DONE_FORCE=false EXIT=1
export TOUR_FILE=${TOUR_FILE:-$HOME/maps/short_tours.yaml}
echo "SCORED RUN: zone $ZONE yaw $YAW tour $TOUR ($TOUR_FILE); exit by ${EXIT_DEADLINE} s, hard stop ${HARD_STOP} s, time available ${TIME_AVAILABLE} s"
exec bash $HOME/maps/start_tour.sh "$TOUR" "$ZONE" "$YAW"
