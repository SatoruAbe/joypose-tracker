"""Measure delivered frames, separate from CAP_PROP_FPS metadata."""
import time
import cv2


def measure(width, height, requested_fps, fourcc=None, seconds=4):
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise RuntimeError('Camera unavailable')
    try:
        if fourcc:
            camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        camera.set(cv2.CAP_PROP_FPS, requested_fps)
        actual_fourcc = int(camera.get(cv2.CAP_PROP_FOURCC))
        codec = ''.join(chr((actual_fourcc >> (8*i)) & 255) for i in range(4))
        reported = camera.get(cv2.CAP_PROP_FPS)
        actual_size = (int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)), int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        for _ in range(5):
            camera.read()
        start = time.perf_counter()
        count = 0
        while time.perf_counter()-start < seconds:
            ok, _ = camera.read()
            count += bool(ok)
        elapsed = time.perf_counter()-start
        return {'requested': (width, height, requested_fps, fourcc), 'actual_size': actual_size,
                'codec': codec, 'reported_fps': round(reported, 2),
                'measured_fps': round(count/elapsed, 2), 'frames': count}
    finally:
        camera.release()


if __name__ == '__main__':
    for mode in ((1280,720,60,None), (1280,720,30,'MJPG'),
                 (640,480,30,'MJPG'), (640,480,30,'YUY2')):
        try:
            print(measure(*mode), flush=True)
        except Exception as exc:
            print(f'{mode}: {exc}', flush=True)
