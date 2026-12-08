import cv2
import numpy as np
from tracker.color_fragments import merge_nearby_fragments


def rectangle(x,y,w,h):
    return np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]],np.int32).reshape(-1,1,2)


def test_occluded_shell_fragments_keep_both_boundaries_and_actual_area():
    a=rectangle(100,100,20,40);b=rectangle(105,160,20,40)
    merged=merge_nearby_fragments([a,b])
    assert len(merged)==1
    assert cv2.boundingRect(merged[0])==cv2.boundingRect(np.concatenate((a,b)))
    assert cv2.contourArea(merged[0])==cv2.contourArea(a)+cv2.contourArea(b)
    observed={tuple(p) for p in np.concatenate((a,b)).reshape(-1,2)}
    assert all(tuple(p) in observed for p in merged[0].reshape(-1,2))


def test_distant_same_color_components_are_separate_candidates():
    assert len(merge_nearby_fragments([rectangle(0,0,20,50),rectangle(250,100,20,50)]))==2
