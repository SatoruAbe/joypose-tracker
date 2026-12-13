"""Machine-local device identities for OpenCV MSMF and Nintendo Bluetooth HID."""
import hashlib
import json
from dataclasses import dataclass

import cv2
import hid
from cv2_enumerate_cameras import enumerate_cameras

from .joycon import JOYCON_PRODUCTS, NINTENDO_VID


@dataclass(frozen=True)
class CameraDevice:
    key: str
    name: str
    index: int

    def label(self):
        return f"{self.name}   [{self.key[:8]}]"


def identity(path):
    data = path if isinstance(path, bytes) else path.encode("utf-8")
    return hashlib.sha256(data.lower()).hexdigest()


def cameras():
    return [CameraDevice(identity(c.path), c.name, c.index)
            for c in enumerate_cameras(cv2.CAP_MSMF) if c.path]


def by_key(devices, key):
    matches = [d for d in devices if d.key == key]
    if len(matches) != 1:
        raise ValueError("選択したカメラを特定できません。接続を確認して一覧を更新してください。")
    return matches[0]


def joycon_list(pid):
    return {identity(d["path"]): d for d in hid.enumerate(NINTENDO_VID, pid) if d.get("path")}


def read_settings(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def joycon_profile(root, side, key):
    if side not in JOYCON_PRODUCTS.values() or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid Joy-Con identifier")
    return root / "settings/joycons" / f"{side}-{key}.json"


def joycon_setup(root):
    import tkinter as tk
    from tkinter import ttk, messagebox
    from .camera_setup import atomic_write
    path = root / "settings/joycons.json"
    previous = read_settings(path)
    win = tk.Tk()
    win.title("Joy-Con の選択")
    frame = ttk.Frame(win, padding=16)
    frame.pack()
    ttk.Label(frame, text="WindowsでBluetoothペアリング後、使用する個体を左右別に選んでください。").grid(row=0,columnspan=2,pady=6)
    boxes, choices = {}, {}
    for i,side in enumerate(JOYCON_PRODUCTS.values(),1):
        ttk.Label(frame,text="左手" if side=="left" else "右手").grid(row=i,column=0)
        boxes[side] = ttk.Combobox(frame,state="readonly",width=52)
        boxes[side].grid(row=i,column=1,pady=4)
    def refresh():
        for pid,side in JOYCON_PRODUCTS.items():
            current = choices.get(side,{}).get(boxes[side].get(),previous.get(side))
            options = {"使用しない":None}
            for k,d in joycon_list(pid).items():
                options[f"{d.get('product_string') or side}  {d.get('serial_number') or ''}  [{k[:8]}]"] = k
            if current and current not in options.values():
                options[f"未接続 [{current[:8]}]"] = current
            choices[side] = options
            boxes[side].configure(values=list(options))
            boxes[side].set(next((n for n,k in options.items() if k==current), "使用しない"))
    def save():
        values = {s:choices[s][b.get()] for s,b in boxes.items()}
        atomic_write(path,lambda f:f.write(json.dumps(values).encode()))
        messagebox.showinfo("保存","選択を保存しました。次回の追跡起動で使用します。")
        win.destroy()
    ttk.Button(frame,text="一覧を更新",command=refresh).grid(row=3,column=0)
    ttk.Button(frame,text="保存",command=save).grid(row=3,column=1)
    refresh()
    win.mainloop()
