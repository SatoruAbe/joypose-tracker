import cv2
import numpy as np
from analyze_video import analyze


def test_offline_detection_counts(tmp_path):
    path = tmp_path / 'synthetic.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 30, (320, 240))
    assert writer.isOpened()
    frame = np.zeros((240, 320, 3), np.uint8)
    frame[40:160, 30:90] = cv2.cvtColor(np.uint8([[[150, 220, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
    frame[40:160, 200:260] = cv2.cvtColor(np.uint8([[[25, 220, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
    for _ in range(3):
        writer.write(frame)
    writer.release()
    report = analyze(path)
    assert report['frames'] == 3
    assert report['left_detected'] == 3
    assert report['right_detected'] == 3
