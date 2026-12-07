"""Joy-Con Bluetooth HID. Host arrival clock shared with video."""
import csv
import json
import struct
import threading
import time
from collections import deque
import hid
from .joycon import NINTENDO_VID, JOYCON_PRODUCTS


def decode(packet, side, arrival):
    if len(packet)<49 or packet[0]!=0x30 or not any(packet[13:49]):
        return []
    return [(arrival-(2-i)*.005, arrival, side, packet[1], i,
             *struct.unpack_from('<6h', bytes(packet), 13+12*i)) for i in range(3)]


def command(dev, seq, code, value):
    data=bytes([1,seq%16]+[0,1,64,64]*2+[code,value]).ljust(49,b'\0')
    if dev.write(data)<0:
        raise OSError('HID write failed')


class Recorder:
    def __init__(self):
        self.stop=threading.Event()
        self.lock=threading.Lock()
        self.reset_time=None
        self.reset_done_time=None
        self.samples={s:deque(maxlen=12000) for s in JOYCON_PRODUCTS.values()}
        self.workers=[]
        for pid,side in JOYCON_PRODUCTS.items():
            worker=threading.Thread(target=self.read,args=(pid,side),daemon=True)
            worker.start()
            self.workers.append(worker)

    def read(self,pid,side):
        while not self.stop.is_set():
            dev=None
            try:
                devices=hid.enumerate(NINTENDO_VID,pid)
                if devices:
                    dev=hid.device()
                    dev.open_path(devices[0]['path'])
                    command(dev,0,0x40,1)
                    self.stop.wait(.08)
                    command(dev,1,3,0x30)
                    last=time.monotonic()
                    while not self.stop.is_set() and time.monotonic()-last<2:
                        packet=dev.read(64,50)
                        now=time.monotonic()
                        rows=decode(packet,side,now)
                        if rows:
                            with self.lock:
                                self.samples[side].extend(rows)
                            last=now
            except OSError:
                pass
            finally:
                if dev:
                    try:
                        dev.close()
                    except OSError:
                        pass
            self.stop.wait(1)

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
