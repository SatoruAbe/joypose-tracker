"""Bounded support logs. Only structured events supplied by the tracker are written."""
from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import platform
import sys
import threading
import traceback

logger = logging.getLogger("joypose.support")
logger.addHandler(logging.NullHandler())
logger.propagate = False


def event(kind, **fields):
    if logger.isEnabledFor(logging.INFO):
        payload = dict(time=datetime.now(timezone.utc).isoformat(timespec="milliseconds"), event=kind, **fields)
        logger.info(json.dumps(payload, ensure_ascii=False))


def failure(component, exc, **fields):
    # Exception messages and full tracebacks can contain device IDs and user paths.
    frames = [f"{Path(f.filename).name}:{f.lineno}:{f.name}" for f in traceback.extract_tb(exc.__traceback__)[-8:]]
    event("error", component=component, exception=type(exc).__name__, errno=getattr(exc,"errno",None),
          winerror=getattr(exc,"winerror",None), frames=frames, **fields)


def run(entry):
    folder = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "JoyPoseTracker/logs"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        old = sorted(folder.glob("session-*.jsonl"), reverse=True)
        for path in old[9:]:
            for f in (path, Path(str(path)+".1")):
                try:
                    f.unlink(missing_ok=True)
                except OSError:
                    pass
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        handler = RotatingFileHandler(folder/f"session-{stamp}-{os.getpid()}.jsonl",
                                      maxBytes=512*1024, backupCount=1, encoding="utf-8")
    except OSError as exc:
        print(f"Support log unavailable ({type(exc).__name__})", file=sys.stderr)
        return entry()
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    previous = threading.excepthook
    def thread_error(args):
        failure("thread", args.exc_value)
        previous(args)
    threading.excepthook = thread_error
    outcome = "completed"
    try:
        event("start", build="calibration-guide-diagnostics-1", os=platform.system(),
              os_version=platform.version(), arch=platform.machine(), python=platform.python_version(),
              modes=[m for m in ("--camera-setup","--marker-layout","--joycon-setup","--steamvr","--demo","--replay")
                     if m in sys.argv], packaged=bool(getattr(sys,"frozen",False)))
        return entry()
    except BaseException as exc:
        if not isinstance(exc,SystemExit) or exc.code not in (None,0):
            outcome="failed"
            failure("application",exc)
        raise
    finally:
        event("exit", outcome=outcome)
        threading.excepthook=previous
        logger.removeHandler(handler)
        handler.close()
