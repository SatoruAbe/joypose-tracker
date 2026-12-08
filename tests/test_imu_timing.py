import numpy as np
import pytest

from tracker.imu_timing import reconstruct_packet_clock


def batched_rows():
    rows=[]
    for packet in range(120):
        arrival=(packet//4*4+3)*.015+.01
        for sample in range(3):
            rows.append({'received_s':arrival,'estimated_s':arrival-(2-sample)*.005,
                         'timer':(250+3*packet)%256,'sample':sample,
                         'sequence':3*packet+sample})
    # The recorder sorts by host-derived times, which interleaves packets and
    # incorrectly sorts numeric counters at wraparound in a Bluetooth burst.
    return sorted(rows,key=lambda r:(r['estimated_s'],r['timer'],r['sample']))


def test_bluetooth_batches_and_counter_wrap_retain_every_sample_in_order():
    rows=batched_rows()
    assert sum(np.diff([r['estimated_s'] for r in rows])==0)>100
    ordered,times,stats=reconstruct_packet_clock(rows)
    assert [r['sequence'] for r in ordered]==list(range(360))
    assert np.all(np.diff(times)>0)
    assert abs(stats['seconds_per_counter_tick']-.005)<.00005
    assert np.max(np.diff(times))<.006


def test_missing_packets_leave_a_gap_instead_of_reordering_remaining_data():
    rows=[r for r in batched_rows() if r['sequence']//3!=50]
    ordered,times,_=reconstruct_packet_clock(rows)
    at=next(i for i,r in enumerate(ordered) if r['sequence']==153)
    assert times[at]-times[at-1]>.015


def test_ambiguous_long_host_gap_is_rejected():
    rows=batched_rows()
    for row in rows:
        if row['sequence']>=180:row['received_s']+=1.
    with pytest.raises(ValueError,match='gap'):
        reconstruct_packet_clock(rows)
