"""Offline HSV detection report for a local recording."""
import argparse
import csv
from pathlib import Path
import cv2
from tracker.color import mask_and_regions
from tracker.config import color_range, load


def analyze(path, config='settings.json', csv_path=None, annotated_path=None, duration=None):
    cfg = load(config)
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise RuntimeError(f'Cannot read video: {path}')
    rows = []
    writer = None
    frame_rate = video.get(cv2.CAP_PROP_FPS)
    if annotated_path:
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if duration:
            frame_rate = max(1, video.get(cv2.CAP_PROP_FRAME_COUNT) / duration)
        writer = cv2.VideoWriter(str(annotated_path), cv2.VideoWriter_fourcc(*'MJPG'),
                                 frame_rate, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f'Cannot create annotated video: {annotated_path}')
    while True:
        ok, frame = video.read()
        if not ok:
            break
        row = {'frame': len(rows)}
        for side in ('left', 'right'):
            _, boxes = mask_and_regions(frame, color_range(cfg, side), cfg['matching']['min_area'])
            row[f'{side}_count'] = len(boxes)
            row[f'{side}_box'] = ' '.join(map(str, boxes[0])) if boxes else ''
            if writer:
                color = (255, 0, 255) if side == 'left' else (0, 220, 255)
                for index, (x, y, w, h) in enumerate(boxes):
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3 if index == 0 else 1)
                    cv2.putText(frame, f'{side} {index+1}', (x, max(12, y-5)),
                                cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
        rows.append(row)
        if writer:
            cv2.rectangle(frame, (0, 0), (550, 35), (0, 0, 0), -1)
            cv2.putText(frame, f'frame {row["frame"]}: L {row["left_count"]}  R {row["right_count"]}',
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 2)
            writer.write(frame)
    fps = video.get(cv2.CAP_PROP_FPS)
    video.release()
    if writer:
        writer.release()
    if csv_path:
        with open(csv_path, 'w', newline='', encoding='utf-8') as output:
            writer = csv.DictWriter(output, fieldnames=['frame', 'left_count', 'left_box', 'right_count', 'right_box'])
            writer.writeheader()
            writer.writerows(rows)
    return {'frames': len(rows), 'fps': fps,
            'left_detected': sum(r['left_count'] > 0 for r in rows),
            'right_detected': sum(r['right_count'] > 0 for r in rows),
            'left_multiple': sum(r['left_count'] > 1 for r in rows),
            'right_multiple': sum(r['right_count'] > 1 for r in rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('video')
    parser.add_argument('--config', default='settings.json')
    parser.add_argument('--csv', help='Optional per-frame detections CSV')
    parser.add_argument('--annotated', help='Output video with colored detection boxes')
    parser.add_argument('--duration', type=float, help='Actual recording duration, to correct playback speed')
    args = parser.parse_args()
    print(analyze(Path(args.video), args.config, args.csv, args.annotated, args.duration))


if __name__ == '__main__':
    main()
