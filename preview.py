"""Live color detection preview; works before camera calibration."""
import argparse
import time
import cv2
import numpy as np
from tracker.camera import capture
from tracker.color import mask_and_regions
from tracker.config import color_range, load, save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='0')
    parser.add_argument('--config', default='settings.json')
    args = parser.parse_args()
    cfg = load(args.config)
    camera = capture(args.source, cfg['camera']['width'], cfg['camera']['height'],
                     cfg['camera']['fps'], cfg['camera'].get('backend', 'msmf'))
    cv2.namedWindow('Yellow HSV settings', cv2.WINDOW_NORMAL)
    sliders = [
        ('Hue min', 'low', 0, 179), ('Hue max', 'high', 0, 179),
        ('Saturation min', 'low', 1, 255), ('Saturation max', 'high', 1, 255),
        ('Value min', 'low', 2, 255), ('Value max', 'high', 2, 255),
    ]
    for label, bound, channel, maximum in sliders:
        cv2.createTrackbar(label, 'Yellow HSV settings', cfg['right'][bound][channel], maximum, lambda _: None)
    previous = time.perf_counter()
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            for label, bound, channel, _ in sliders:
                cfg['right'][bound][channel] = cv2.getTrackbarPos(label, 'Yellow HSV settings')
            now = time.perf_counter()
            fps = 1 / max(now-previous, 1e-6)
            previous = now
            panel = frame.copy()
            masks = []
            for side, color in (('left', (255, 0, 255)), ('right', (0, 200, 255))):
                mask, boxes = mask_and_regions(frame, color_range(cfg, side), cfg['matching']['min_area'])
                masks.append(mask)
                label = f'{side.upper()}: {"DETECTED" if boxes else "NOT FOUND"}'
                for x, y, w, h in boxes[:3]:
                    cv2.rectangle(panel, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(panel, side.upper(), (x, max(y-6, 12)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2)
                cv2.putText(panel, label, (12, 28 if side == 'left' else 55),
                            cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2)
            cv2.putText(panel, f'{fps:.1f} FPS   S: save   Q: quit', (12, 82), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,255,255), 2)
            cv2.imshow('Joy-Con camera preview', panel)
            cv2.imshow('Joy-Con HSV masks', np.hstack(masks))
            key = cv2.waitKey(1) & 255
            if key == ord('s'):
                save(args.config, cfg)
            if key == ord('q'):
                break
    finally:
        save(args.config, cfg)
        camera.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
