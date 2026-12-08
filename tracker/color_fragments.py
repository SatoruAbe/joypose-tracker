"""Group nearby fragments of one controller's shell without filling the hand."""
import cv2
import numpy as np
from scipy.spatial.distance import cdist


def join_contours(contours):
    """A boundary-point walk whose zero-width bridges add no observed area.

    Used for point containment, bounding boxes and contourArea, not for drawing
    a filled segmentation mask. Every point belongs to an observed component.
    """
    root=contours[0][0:1]
    parts=[]
    for contour in contours:
        if cv2.contourArea(contour,oriented=True)<0:
            contour=contour[::-1]
        parts.extend((root,contour,contour[0:1],root))
    return np.concatenate(parts).astype(np.int32)


def merge_nearby_fragments(contours, max_span_px=320):
    groups=[[c] for c in contours]
    changed=True
    while changed:
        changed=False
        for i in range(len(groups)):
            if changed:break
            for j in range(i+1,len(groups)):
                a=np.concatenate(groups[i]);b=np.concatenate(groups[j])
                combined=np.concatenate((a,b))
                if max(cv2.boundingRect(combined)[2:])>max_span_px:
                    continue
                span=max(*cv2.boundingRect(a)[2:],*cv2.boundingRect(b)[2:])
                distance=cdist(a.reshape(-1,2),b.reshape(-1,2)).min()
                if distance<=.6*span:
                    groups[i]+=groups.pop(j)
                    changed=True
                    break
    return [join_contours(g) if len(g)>1 else g[0] for g in groups]
