"""Edit and measure rigid marker layouts. Lengths in this editor are millimetres."""
from collections import deque
from datetime import datetime
import json
import shutil
import time
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from calibrate_headset_markers import relative_pose, summarize
from tracker.diagnostics import failure
from tracker.image_controls import apply_controls, load_controls, profile_path
from tracker.devices import cameras
from tracker.camera import capture
from tracker.camera_setup import selected_camera, calibration_path
from tracker.markers import Calibration, MarkerTracker


class Layout:
    def __init__(self, directory, side):
        self.side = side
        self.head = side == "head"
        self.path = directory / ("headset_marker_layout.json" if self.head else "cube_imu.json")
        self.data = json.loads(self.path.read_text(encoding="utf-8"))
        self.entries = (self.data["markers"] if self.head else
                        {str(m["id"]): m for m in self.data["sides"][side]["markers"]})
        self.ids = sorted(set(map(int, self.entries)) | ({1} if self.head else set()))

    def pose(self, marker):
        m = self.entries.get(str(marker), {})
        if self.head:
            return np.array(m.get("translation_mm", [0., 0., 0.])), np.array(m.get("rotation_matrix", np.eye(3)))
        return 1000 * np.array(m["offset_m"]), np.array(m["rotation"])

    def edge(self, marker):
        return (self.data["black_edge_mm"][str(marker)] / 1000 if self.head
                else self.data["sides"][self.side]["marker_side_m"])

    def save(self, marker, xyz, rotation):
        if not np.isfinite(xyz).all() or not np.isfinite(rotation).all():
            raise ValueError("位置と角度には有限の数値を指定してください")
        if self.head:
            self.entries[str(marker)] = dict(translation_mm=xyz.tolist(), rotation_matrix=rotation.tolist(),
                quaternion_xyzw=Rotation.from_matrix(rotation).as_quat().tolist(), distance_mm=float(np.linalg.norm(xyz)))
        else:
            self.entries[str(marker)].update(offset_m=(xyz/1000).tolist(), rotation=rotation.tolist())
        shutil.copy2(self.path, self.path.with_suffix(datetime.now().strftime(".%Y%m%d-%H%M%S-%f.bak")))
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
        temp.replace(self.path)


def learn(layout, reference, target, root):
    import sys
    from tracker.devices import read_settings
    if getattr(sys,"frozen",False) and not read_settings(root/"settings/camera.json").get("id"):
        raise ValueError("Camera-Setup.cmd で使用するカメラと校正値を登録してください")
    source = selected_camera(root)
    cal = Calibration.load(calibration_path(root,source))
    camera = capture(source, *cal.image_size)
    history = deque(maxlen=120)
    window = "Marker layout - ESC to cancel"
    try:
        ok, frame = camera.read()
        if not ok:
            raise RuntimeError("カメラ画像を取得できません")
        device = next((d for d in cameras() if d.index == source),None)
        values = load_controls(root,device) if device and profile_path(root,device).exists() else {"gain":255}
        apply_controls(camera, values)
        K, dist = cal.for_frame((frame.shape[1], frame.shape[0]))
        trackers = {i: MarkerTracker(K, dist, layout.edge(i), (i,), min_side_px=35) for i in (reference,target)}
        detector = trackers[target].detector
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("カメラ画像を取得できません")
            corners, ids, _ = detector.detectMarkers(frame)
            poses = {}
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                numbers = ids.flatten().tolist()
                for i in trackers:
                    if numbers.count(i) == 1:
                        obs = trackers[i].estimate(i, corners[numbers.index(i)], time.monotonic())
                        if obs.valid:
                            poses[i] = obs.pose
            if len(poses) == 2:
                history.append(relative_pose(poses[reference], poses[target]))
                result = summarize(history)
                if result:
                    p, r = layout.pose(reference)
                    return p + r @ result["translation_mm"], r @ result["rotation_matrix"]
            cv2.putText(frame, f"Show ID {reference} + {target}   Samples: {len(history)}   Esc: cancel",
                        (16,35), 0, .8, (0,255,255), 2)
            cv2.imshow(window, frame)
            if cv2.waitKey(1) & 255 == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return None
    finally:
        camera.release()
        cv2.destroyAllWindows()


def edit(root):
    win = tk.Tk()
    win.title("Joy-Con マーカー配置")
    frame = ttk.Frame(win, padding=18)
    frame.pack()
    names = {"ヘッドセット":"head", "左 Joy-Con":"left", "右 Joy-Con":"right"}
    boxes = []
    for col, (title, values) in enumerate([("治具", list(names)), ("設定するID", ()), ("学習の基準ID", ())]):
        ttk.Label(frame, text=title).grid(row=0, column=col, sticky="w")
        box = ttk.Combobox(frame, state="readonly", values=values, width=15)
        box.grid(row=1, column=col, padx=3)
        boxes.append(box)
    device, target, ref = boxes
    fields = []
    for i, label in enumerate(("X mm","Y mm","Z mm","RX °","RY °","RZ °")):
        col, row = i%3, 3 + 2*(i//3)
        ttk.Label(frame,text=label).grid(row=row,column=col,sticky="w")
        field = ttk.Entry(frame,width=17)
        field.grid(row=row+1,column=col)
        fields.append(field)
    status = tk.StringVar()
    def layout():
        return Layout(root/"configs", names[device.get()])
    def display(p, r):
        for f,v in zip(fields, [*p, *Rotation.from_matrix(r).as_euler("xyz",degrees=True)]):
            f.delete(0, tk.END)
            f.insert(0, f"{v:.6f}")
    def select_target(event=None):
        model = layout()
        i = int(target.get())
        ref.configure(values=[n for n in model.ids if n != i])
        ref.current(0)
        display(*model.pose(i))
        status.set("位置と角度を編集するか、基準IDと対象IDを一緒に撮影してください。")
    def select_device(event=None):
        target.configure(values=layout().ids)
        target.current(1)
        select_target()
    def measure():
        try:
            result = learn(layout(), int(ref.get()), int(target.get()), root)
            if result is not None:
                display(*result)
                status.set("学習結果を表示しました。「保存」で設定に反映します。")
        except Exception as exc:
            failure("layout_editor",exc)
            messagebox.showerror("学習できません", str(exc))
    def save():
        try:
            values = np.array([float(f.get()) for f in fields])
            layout().save(int(target.get()), values[:3], Rotation.from_euler("xyz", values[3:], degrees=True).as_matrix())
            status.set("保存しました。次回の追跡起動時に反映します。")
        except Exception as exc:
            failure("layout_editor",exc)
            messagebox.showerror("保存できません", str(exc))
    ttk.Label(frame,textvariable=status).grid(row=7,column=0,columnspan=3,pady=12)
    ttk.Button(frame,text="カメラで学習",command=measure).grid(row=8,column=0)
    ttk.Button(frame,text="保存",command=save).grid(row=8,column=1)
    ttk.Button(frame,text="閉じる",command=win.destroy).grid(row=8,column=2)
    device.bind("<<ComboboxSelected>>",select_device)
    target.bind("<<ComboboxSelected>>",select_target)
    device.current(0)
    select_device()
    win.mainloop()
