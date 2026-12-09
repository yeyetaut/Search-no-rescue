"""Cheap logging for our nodes on ROS 2 Foxy (9 Dec 2026).

rclpy's logger (Foxy) finds its caller on EVERY call, throttled or not: inspect.getframeinfo() reads the source
file and os.path.realpath() stats each directory of its path. On the Jetson that is ~5-15 ms a call, and the
profile of a still run (cProfile, 9 Dec) had it taking 70 % of the control loop's time and ~10 % of the ROS
callback thread, all while holding Python's GIL (and the control thread holds cb_lock while it logs).

FastLogger keeps rclpy's interface (debug/info/warn/warning/error/fatal with throttle_duration_sec, once,
skip_first) but does the filter bookkeeping per call site from sys._getframe (a few microseconds), and hands
the lines that are printed straight to rcutils with the caller's function, file and line, as rclpy would.
Nodes get it through FastLogMixin: class MyNode(FastLogMixin, Node).
"""

import sys
import time


class FastLogger:
    def __init__(self, logger, emit=None, clock=time.monotonic):
        self._logger = logger
        self._clock = clock
        self._sites = {}               # call site -> [last time printed or None, calls seen]
        self._sev = None
        self._emit = emit
        if emit is None:
            try:
                from rclpy.impl.implementation_singleton import rclpy_logging_implementation as impl
                from rclpy.logging import LoggingSeverity
                c_log, name = impl.rclpy_logging_rcutils_log, logger.name
                self._emit = lambda sev, msg, f: c_log(sev, name, msg, f.f_code.co_name, f.f_code.co_filename,
                                                      f.f_lineno)
                self._sev = LoggingSeverity
            except Exception:  # noqa: BLE001 - another rclpy: print through the normal logger
                self._emit = lambda sev, msg, f: logger.log(msg, sev)

    def __getattr__(self, name):       # name, set_level, get_child, is_enabled_for, ...
        return getattr(self._logger, name)

    def _severity(self, name):
        if self._sev is None:
            return name.upper()
        return getattr(self._sev, name.upper())

    def _log(self, sev_name, message, throttle_duration_sec=None, once=False, skip_first=False, **_):
        sev = self._severity(sev_name)
        if self._sev is not None and not self._logger.is_enabled_for(sev):
            return False
        f = sys._getframe(2)
        if throttle_duration_sec or once or skip_first:
            key = (f.f_code, f.f_lineno)
            site = self._sites.get(key)
            if site is None:
                site = self._sites[key] = [None, 0]
            site[1] += 1
            if skip_first and site[1] == 1:
                return False
            if once and site[0] is not None:
                return False
            now = self._clock()
            if throttle_duration_sec and site[0] is not None and now - site[0] < throttle_duration_sec:
                return False
            site[0] = now
        self._emit(sev, str(message), f)
        return True

    def debug(self, message, **kw):
        return self._log('debug', message, **kw)

    def info(self, message, **kw):
        return self._log('info', message, **kw)

    def warn(self, message, **kw):
        return self._log('warn', message, **kw)

    def warning(self, message, **kw):
        return self._log('warn', message, **kw)

    def error(self, message, **kw):
        return self._log('error', message, **kw)

    def fatal(self, message, **kw):
        return self._log('fatal', message, **kw)


class FastLogMixin:
    """Put before Node in the bases: get_logger() then returns a FastLogger around the node's logger."""

    def get_logger(self):
        fl = self.__dict__.get('_fast_logger')
        if fl is None:
            fl = self.__dict__['_fast_logger'] = FastLogger(super().get_logger())
        return fl
