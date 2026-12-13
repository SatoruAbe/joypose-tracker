"""Joy-Con Bluetooth HID. Host arrival clock shared with video."""
import csv
import json
import math
import struct
import threading
import time
from collections import deque
import hid
from .diagnostics import event, failure
from .joycon import NINTENDO_VID, JOYCON_PRODUCTS


def decode(packet, side, arrival):
    if len(packet)<49 or packet[0]!=0x30 or not any(packet[13:49]):
        return []
    return [(arrival-(2-i)*.005, arrival, side, packet[1], i,
             *struct.unpack_from('<6h', bytes(packet), 13+12*i)) for i in range(3)]


def touch_input(packet, side):
    """Translate a Nintendo 0x30 full report into Touch buttons and stick axes."""
    left = side == 'left'
    buttons = packet[5 if left else 3]
    shared = packet[4]
    # X/Y on left = left/up arrows. A/B on right = A/B.
    bits = [buttons & (8 if left else 8), buttons & (2 if left else 4),
            shared & (8 if left else 4), buttons & 128, buttons & 64,
            shared & (1 if left else 2)]
    mask = sum(bool(value) << i for i, value in enumerate(bits))
    a, b, c = packet[6:9] if left else packet[9:12]
    x = ((a | ((b & 15) << 8)) - 2048) / 1600
    y = (((b >> 4) | (c << 4)) - 2048) / 1600
    # Suppress measured neutral offsets and keep the response continuous at the edge.
    radius = math.hypot(x, y)
    deadzone = .20
    if radius <= deadzone:
        return mask, 0., 0.
    scale = (min(radius, 1.) - deadzone) / ((1. - deadzone) * radius)
    return mask, x * scale, y * scale


def command(dev, seq, code, value):
    data=bytes([1,seq%16]+[0,1,64,64]*2+[code,value]).ljust(49,b'\0')
    if dev.write(data)<0:
        raise OSError('HID write failed')


class Recorder:
    def __init__(self, selected=None):
        self.selected = None if selected is None else dict(selected)
        self.stop=threading.Event()
        self.lock=threading.Lock()
        self.reset_time=None
        self.reset_done_time=None
        self.samples={s:deque(maxlen=12000) for s in JOYCON_PRODUCTS.values()}
        self.controls={}
        self.workers=[]
        for pid,side in JOYCON_PRODUCTS.items():
            worker=threading.Thread(target=self.read,args=(pid,side),daemon=True)
            worker.start()
            self.workers.append(worker)

    def read(self,pid,side):
        from .devices import joycon_list
        key = self.selected.get(side) if self.selected is not None else None
        if self.selected is not None and key is None:
            return
        last_status = None
        last_error = -float("inf")
        while not self.stop.is_set():
            dev=None
            try:
                devices=joycon_list(pid)
                if key is None and len(devices) == 1:
                    key = next(iter(devices))
                status = (len(devices), key in devices)
                if status != last_status:
                    event("hid_scan", side=side, candidates=status[0], selected_present=status[1])
                    last_status=status
                if key in devices:
                    dev=hid.device()
                    dev.open_path(devices[key]['path'])
                    command(dev,0,0x40,1)
                    self.stop.wait(.08)
                    command(dev,1,3,0x30)
                    last=time.monotonic()
                    while not self.stop.is_set() and time.monotonic()-last<2:
                        packet=dev.read(64,50)
                        now=time.monotonic()
                        rows=decode(packet,side,now)
                        if len(packet) >= 49 and packet[0] == 0x30:
                            with self.lock:
                                self.controls[side] = now, touch_input(packet,side)
                        if rows:
                            with self.lock:
                                self.samples[side].extend(rows)
                            last=now
            except OSError as exc:
                if time.monotonic()-last_error >= 30:
                    failure("hid_read",exc,side=side)
                    last_error=time.monotonic()
            finally:
                if dev:
                    try:
                        dev.close()
                    except OSError:
                        pass
            self.stop.wait(1)

    def current_controls(self, now):
        with self.lock:
            return {s:v for s,(t,v) in self.controls.items() if now-t < .25}

    def status(self):
        now=time.monotonic()
        with self.lock:
            return '   '.join(s[0].upper()+(' LIVE' if q and now-q[-1][1]<.3 else ' NO DATA')
                              for s,q in self.samples.items())

    def reset_reference(self, when=None):
        """Start a new software IMU epoch and keep the countdown for bias estimation."""
        when=time.monotonic() if when is None else float(when)
        with self.lock:
            self.reset_time=when
            self.reset_done_time=None
            for queue in self.samples.values():
                queue.clear()
        return when

    def complete_reset(self, when=None):
        """Mark the end of the stationary bias window, before pose setup."""
        when=time.monotonic() if when is None else float(when)
        with self.lock:
            if self.reset_time is None or when < self.reset_time:
                raise ValueError('IMU reset has not started')
            self.reset_done_time=when
        return when

    def finish(self,path,times):
        self.stop.set()
        for worker in self.workers:
            worker.join(1)
        if not times:
            return
        with self.lock:
            reset_time=self.reset_time
            reset_done_time=self.reset_done_time
            samples={side:list(queue) for side,queue in self.samples.items()}
        with path.with_suffix('.frames.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['frame','time_s'])
            w.writerows((i,t-times[0]) for i,t in enumerate(times))
        with path.with_suffix('.imu.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow('estimated_s received_s side timer sample ax_raw ay_raw az_raw gx_raw gy_raw gz_raw'.split())
            for t,rx,*data in sorted(a for q in samples.values() for a in q):
                if (reset_time if reset_time is not None else times[0])<=t<=times[-1]:
                    w.writerow([t-times[0],rx-times[0],*data])
        if reset_time is not None:
            metadata={
                'imu_reset': 'software_epoch_and_gyro_bias_window',
                'reset_before_video_s': round(times[0]-reset_time,6),
                'imu_preroll_samples': {side:sum(reset_time<=row[0]<times[0]
                                                for row in queue)
                                        for side,queue in samples.items()},
                'imu_video_samples': {side:sum(times[0]<=row[0]<=times[-1]
                                              for row in queue)
                                      for side,queue in samples.items()},
            }
            if reset_done_time is not None:
                metadata['calibration_completed_before_video_s'] = round(
                    times[0]-reset_done_time,6)
                metadata['calibration_duration_s'] = round(
                    reset_done_time-reset_time,6)
                metadata['imu_calibration_samples'] = {
                    side:sum(reset_time<=row[0]<reset_done_time for row in queue)
                    for side,queue in samples.items()}
            path.with_suffix('.recording.json').write_text(
                json.dumps(metadata,indent=2),encoding='utf-8')
