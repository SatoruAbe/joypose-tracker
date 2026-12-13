import cv2
import numpy as np

from tracker.camera_guide import GUIDES, board_outline, draw_guide, target_outline


def projected_board(step):
    src = np.full((450,600),255,np.uint8)
    for y in range(7):
        for x in range(10):
            if (x+y)%2==0:
                src[50+y*50:100+y*50,50+x*50:100+x*50]=0
    board = np.float32([[50,50],[550,50],[550,400],[50,400]])
    target = target_outline(640,360,step)
    transform = cv2.getPerspectiveTransform(board,target)
    image = cv2.warpPerspective(src,transform,(640,360),borderValue=215)
    return cv2.cvtColor(image,cv2.COLOR_GRAY2BGR), target


def test_all_guided_poses_and_rotated_corner_order():
    for step in range(len(GUIDES)):
        image,target = projected_board(step)
        ok,corners = cv2.findChessboardCorners(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(9,6))
        assert ok
        for ordered in [corners,corners[::-1]]:
            outline = board_outline(ordered)
            assert min(np.max(np.linalg.norm(q-target,axis=1)) for q in (outline,np.roll(outline,2,axis=0))) < 2
        assert '合っています' in draw_guide(image,step)


def test_wrong_pose_and_missing_board():
    image,_ = projected_board(1)
    assert '合わせて' in draw_guide(image,3)
    assert '盤全体' in draw_guide(np.zeros_like(image),0)
