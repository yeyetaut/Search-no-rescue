"""Patch car_control_test.cpp: reverse speed PID + no integration before the car moves."""
import sys
p = sys.argv[1]
s = open(p).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:80]
    s = s.replace(old, new)

rep("""//    [throttle_min, throttle_max]. Reverse and stop always stay open-loop (the Arduino's
//    brake -> reverse sequence must not be fought by a controller).""",
"""//    [throttle_min, throttle_max]. Reverse (target <= -0.1, 3 Dec 2026): the same PID on backward speed,
//    on reverse throttle rev_throttle_slow (97) .. rev_throttle_fast (95). It never sends 100 while
//    reversing (that would restart the Arduino's brake -> reverse sequence) and holds the open-loop
//    rev_throttle_ff until the car really moves backwards. Stop always stays open-loop.
//  - both directions: the integral only runs once the car moves (|speed| > move_speed), so the
//    1-2 s start-up doesn't wind it up.""")

rep("""        odom_timeout_ = declare_parameter("odom_timeout", 0.5);""",
"""        odom_timeout_ = declare_parameter("odom_timeout", 0.5);
        rev_kp_ = declare_parameter("rev_speed_kp", 2.0);
        rev_ki_ = declare_parameter("rev_speed_ki", 1.0);
        rev_throttle_ff_ = declare_parameter("rev_throttle_ff", 96.0);
        rev_throttle_slow_ = declare_parameter("rev_throttle_slow", 97);   // slowest reverse value
        rev_throttle_fast_ = declare_parameter("rev_throttle_fast", 95);   // fastest reverse value
        move_speed_ = declare_parameter("move_speed", 0.05);""")

# PID: generic over direction (dir = +1 forward, -1 reverse); reverse works on 'effort' = 100 - throttle
start = s.index("    int pidThrottle(double dt)")
end_tok = "        return throttle;\n    }\n"
end = s.index(end_tok, start) + len(end_tok)
s = s[:start] + """    int pidThrottle(double dt)
    {
        const bool rev = target_speed_ < 0.0;
        if (rev != last_rev_)
        {
            resetPid();                                               // direction change: fresh integral
            last_rev_ = rev;
        }
        // work in the driving direction: speeds and 'effort' are positive both ways
        const double target = std::fabs(target_speed_);
        const double meas = rev ? -measured_speed_ : measured_speed_;
        const double kp = rev ? rev_kp_ : kp_, ki = rev ? rev_ki_ : ki_;
        const double ff = rev ? 100.0 - rev_throttle_ff_ : throttle_ff_ + throttle_ff_per_mps_ * target_speed_ - 100.0;
        const double lo = rev ? 100.0 - rev_throttle_slow_ : throttle_min_ - 100.0;
        const double hi = rev ? 100.0 - rev_throttle_fast_ : throttle_max_ - 100.0;
        const bool moving = meas > move_speed_;

        double err = target - meas;
        double p = kp * err;
        double d = 0.0;
        if (!rev && !std::isnan(prev_measured_))
        {
            d = -kd_ * (measured_speed_ - prev_measured_) / dt;     // derivative on measurement: no kick
        }
        prev_measured_ = measured_speed_;
        double out;
        if (rev && !moving)
        {
            out = ff;                                                 // let the brake -> reverse sequence finish
        }
        else
        {
            double new_int = std::clamp(integral_ + err * dt, -i_limit_, i_limit_);
            double trial = ff + p + ki * new_int + d;
            bool sat_hi = trial > hi && err > 0;
            bool sat_lo = trial < lo && err < 0;
            if (moving && !sat_hi && !sat_lo)
            {
                integral_ = new_int;                                  // anti-windup + no wind-up at the start
            }
            out = ff + p + ki * integral_ + d;
        }
        double effort = std::clamp(std::round(out), lo, hi);
        int throttle = static_cast<int>(rev ? 100.0 - effort : 100.0 + effort);

        std_msgs::msg::Float32MultiArray dbg;
        dbg.data = {static_cast<float>(target_speed_), static_cast<float>(measured_speed_),
                    static_cast<float>(throttle), static_cast<float>(p), static_cast<float>(ki * integral_),
                    static_cast<float>(d)};
        debug_pub_->publish(dbg);
        return throttle;
    }
""" + s[end:]

rep("""            if (speed_pid_enabled_ && target_speed_ >= 0.1 && odom_fresh)""",
    """            if (speed_pid_enabled_ && std::fabs(target_speed_) >= 0.1 && odom_fresh)""")
rep("""                if (speed_pid_enabled_ && target_speed_ >= 0.1 && !odom_fresh)""",
    """                if (speed_pid_enabled_ && std::fabs(target_speed_) >= 0.1 && !odom_fresh)""")

rep("""            else if (n == "odom_timeout") odom_timeout_ = prm.as_double();""",
"""            else if (n == "odom_timeout") odom_timeout_ = prm.as_double();
            else if (n == "rev_speed_kp") rev_kp_ = prm.as_double();
            else if (n == "rev_speed_ki") rev_ki_ = prm.as_double();
            else if (n == "rev_throttle_ff") rev_throttle_ff_ = prm.as_double();
            else if (n == "rev_throttle_slow") rev_throttle_slow_ = prm.as_int();
            else if (n == "rev_throttle_fast") rev_throttle_fast_ = prm.as_int();
            else if (n == "move_speed") move_speed_ = prm.as_double();""")
rep("""        throttle_max_ = std::clamp(throttle_max_, throttle_min_, 105);
        resetPid();""", """        throttle_max_ = std::clamp(throttle_max_, throttle_min_, 105);
        rev_throttle_fast_ = std::clamp(rev_throttle_fast_, 95, 99);          // course: min throttle 95
        rev_throttle_slow_ = std::clamp(rev_throttle_slow_, rev_throttle_fast_, 99);
        resetPid();""")
rep("""    double measured_speed_ = 0.0;
""", """    double measured_speed_ = 0.0;
    double rev_kp_ = 2.0, rev_ki_ = 1.0, rev_throttle_ff_ = 96.0, move_speed_ = 0.05;
    int rev_throttle_slow_ = 97, rev_throttle_fast_ = 95;
    bool last_rev_ = false;
""")
open(p, 'w').write(s)
print('patched')
