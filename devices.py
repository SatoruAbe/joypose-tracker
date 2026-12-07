"""Minimal Joy-Con connection monitor; no camera calibration or CAD needed."""
import time
import cv2
import numpy as np
from tracker.joycon import discover


def main():
    cv2.namedWindow('Joy-Con Bluetooth status', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Joy-Con Bluetooth status', 760, 320)
    found = {}
    last_scan = -1e9
    while True:
        now = time.monotonic()
        if now - last_scan >= 2:
            try:
                found = discover()
                error = None
            except Exception as exc:
                found = {}
                error = f'HID scan failed: {type(exc).__name__}: {exc}'
            last_scan = now
        canvas = np.full((320, 760, 3), (35, 35, 35), np.uint8)
        cv2.putText(canvas, 'Joy-Con HID connection monitor', (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255,255,255), 2)
        for y, side, label in [(110, 'left', 'LEFT (purple)'), (190, 'right', 'RIGHT (yellow)')]:
            state = found.get(side)
            color = (80, 210, 80) if state and state.openable else (0, 180, 255) if state else (90, 90, 230)
            status = 'HID OPEN' if state and state.openable else 'DETECTED' if state else 'NOT FOUND'
            cv2.circle(canvas, (36, y), 13, color, -1)
            cv2.putText(canvas, f'{label}: {status}', (65, y+8), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 2)
            if state:
                cv2.putText(canvas, state.detail[:90], (65, y+33), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (200,200,200), 1)
        footer = error or 'Read-only detection; IMU streaming is not implemented. Press Q to quit.'
        cv2.putText(canvas, footer[:98], (24, 283), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220,220,220), 1)
        cv2.imshow('Joy-Con Bluetooth status', canvas)
        if cv2.waitKey(30) & 255 == ord('q'):
            break
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
