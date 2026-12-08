"""Offline packet-counter clock reconstruction for recorded Joy-Con IMU data.

The 8-bit counter is a relative ordering cue, not an assumed hardware clock.
Its rate and offset are fitted to host arrivals; Bluetooth batching is kept
out of the integration intervals. This fit uses the entire recording.
"""
from collections import defaultdict

import numpy as np
from scipy.optimize import least_squares


def reconstruct_packet_clock(rows):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        arrival = float(row['received_s'])
        timer, sample = int(row['timer']), int(row['sample'])
        if sample not in (0, 1, 2) or not 0 <= timer < 256:
            raise ValueError('Invalid Joy-Con timer/sample')
        if sample in groups[arrival][timer]:
            raise ValueError('Ambiguous duplicate IMU packet/sample')
        groups[arrival][timer][sample] = row
    packets, ticks, arrivals = [], [], []
    previous_timer = previous_arrival = None
    tick = 0
    for arrival, packet_group in sorted(groups.items()):
        if previous_arrival is not None and arrival-previous_arrival > .5:
            raise ValueError('Host gap too large to unwrap the 8-bit counter safely')
        timers = sorted(packet_group)
        if previous_timer is None:
            gaps = np.diff(timers + [timers[0]+256])
            start = (int(np.argmax(gaps))+1) % len(timers)
            timers = timers[start:] + timers[:start]
        else:
            timers.sort(key=lambda timer: (timer-previous_timer) % 256)
        for timer in timers:
            delta = 0 if previous_timer is None else (timer-previous_timer) % 256
            if previous_timer is not None and not 0 < delta < 128:
                raise ValueError('Ambiguous or repeated Joy-Con counter')
            tick += delta
            ticks.append(tick)
            arrivals.append(arrival)
            packets.append(packet_group[timer])
            previous_timer = timer
        previous_arrival = arrival
    ticks, arrivals = np.asarray(ticks, float), np.asarray(arrivals, float)
    if len(ticks) < 10 or np.ptp(arrivals) < .1:
        raise ValueError('Insufficient packet history for clock reconstruction')
    nominal = ticks*.005
    fit = least_squares(lambda p: p[0]*nominal+p[1]-arrivals,
                        [1., np.median(arrivals-nominal)], loss='soft_l1', f_scale=.01,
                        bounds=([.9, -np.inf], [1.1, np.inf]))
    rate = fit.x[0]*.005
    # Lower arrival envelope approximates transport delay, which is not known
    # from this log. It must not be presented as a measured camera/IMU latency.
    offset = np.percentile(arrivals-rate*ticks, 10)
    ends = rate*ticks+offset
    residual = arrivals-ends
    if np.percentile(residual, 95)-np.percentile(residual, 5) > .25:
        raise ValueError('Packet counter is not consistent with the host clock')
    ordered, times = [], []
    for index, packet in enumerate(packets):
        spacing = min(.005, (ends[index]-ends[index-1])/3) if index else .005
        for sample, row in sorted(packet.items()):
            ordered.append(row)
            times.append(ends[index]-(2-sample)*spacing)
    times = np.asarray(times)
    if len(ordered) != len(rows) or np.any(np.diff(times) <= 0):
        raise ValueError('Clock reconstruction lost or reordered samples')
    diagnostics = {'samples': len(times), 'packets': len(packets),
                   'seconds_per_counter_tick': float(rate),
                   'arrival_residual_p95_ms': float(np.percentile(residual, 95)*1000)}
    return ordered, times, diagnostics
