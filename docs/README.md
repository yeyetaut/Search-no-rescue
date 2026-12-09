# Docs

**Current:** [handover-2026-12-09](handover-2026-12-09/README.md) (9 Dec) and [`TODO.md`](../TODO.md). Older: [next-car-session](next-car-session/README.md): the ordered checklist for the next visit to the car.
**Run day:** the launch line and per-run settings are at the end of [car-tests-2026-12-05](car-tests-2026-12-05/README.md#run-day-launch-line).

Each dated folder is the write-up of one session on the car. It keeps that day's logs (`logs/`) and the one-off
scripts used (`tools/`) next to it, so the numbers can be traced back. Tools still in use have moved into the package
(`sar_mission/`) or to [`tools/`](../tools/).

| Date | Folder | What happened |
|---|---|---|
| 9 Dec | [handover-2026-12-09](handover-2026-12-09/README.md) | **handover**: localisation test (works; skyline broken on real frames), 6 autonomous goal drives (1 reached), CPU split, session recording/report, car-only scripts in `tools/car/` |
| 7 Dec | [premap-2026-12-07](premap-2026-12-07/README.md) | arena mapped by hand with the controller (76 m, 0 tracking jumps); why loop closures were rejected and the fix; heading drift after fast spins |
| 5 Dec | [car-tests-2026-12-05](car-tests-2026-12-05/README.md) | static tests still to do: obstacles, poster range, impact threshold; run-day launch line |
| 4 Dec | [manual-mapping-2026-12-04](manual-mapping-2026-12-04/README.md) | how to map by hand with the controller (after the self-driving mapping failed) |
| 4 Dec | [depth-fixes-2026-12-04](depth-fixes-2026-12-04/README.md) | floor calibration, low obstacles, plain and glass walls; ZED odometry ~2 m short at the far wall |
| 3 Dec | [tuning-2026-12-03](tuning-2026-12-03/README.md) | speed PID, reverse, turning circle |
| 3 Dec | [live-slam-2026-12-03](live-slam-2026-12-03/README.md) | live SLAM (mapping bonus) and the glass wall: what's left |
| 2 Dec | [tuning-2026-12-02](tuning-2026-12-02/README.md) | steering trim and heading PID; the ZED is probably twisted on its mount |
