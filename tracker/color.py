from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class HSVRange:
    low: tuple
    high: tuple


def mask_and_regions(frame, hsv_range, min_area=250):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    low, high = np.array(hsv_range.low, np.uint8), np.array(hsv_range.high, np.uint8)
    if low[0] <= high[0]:
        mask = cv2.inRange(hsv, low, high)
    else:
        a = cv2.inRange(hsv, np.array((0, low[1], low[2]), np.uint8), high)
        b = cv2.inRange(hsv, low, np.array((179, high[1], high[2]), np.uint8))
        mask = cv2.bitwise_or(a, b)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes = [tuple(map(int, stats[i, :4])) for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return mask, boxes


def range_from_patch(frame, box, hue_margin=12, sv_margin=45):
    x, y, w, h = box
    patch = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2HSV).reshape(-1, 3)
    if not len(patch):
        raise ValueError('Empty HSV registration patch')
    center = np.median(patch, axis=0).astype(int)
    return HSVRange((max(0, center[0]-hue_margin), max(0, center[1]-sv_margin), max(0, center[2]-sv_margin)),
                    (min(179, center[0]+hue_margin), min(255, center[1]+sv_margin), min(255, center[2]+sv_margin)))
