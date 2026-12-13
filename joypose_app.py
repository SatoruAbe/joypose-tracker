"""Windows executable entry point. Start logging before loading native dependencies."""
from tracker.diagnostics import run

def start():
    from marker_imu_tracker import main
    return main()

if __name__ == "__main__":
    run(start)
