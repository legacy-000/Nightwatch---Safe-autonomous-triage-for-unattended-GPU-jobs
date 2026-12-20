"""Ask Windows not to go to sleep because of idleness while the watcher is running.

SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) is the same request a video player makes.
It stops the idle timer (3-5 minutes on this laptop's default plan) from putting the machine to sleep and
costs nothing else: the screen may still turn off. The request lives as long as the calling thread/process,
so a crashed watcher releases it automatically.

What it can NOT stop: closing the lid (lid-close policy), choosing Sleep/Shut down, pressing the power
button, a flat battery, or Windows updates restarting the machine. After any of those the watcher is
simply not running; the heartbeat and the dead-man check (run from another machine) are what notice.

Non-Windows: returns False. Use `systemd-inhibit --what=sleep python -m triage.watch ...` there.
"""
from __future__ import annotations

import sys

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def keep_awake() -> bool:
    """True if Windows accepted the request."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
    except Exception:
        return False


def release() -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        except Exception:
            pass
