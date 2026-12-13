"""Camera selection and chessboard calibration for the portable Windows app."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from .camera import capture, fit_chessboard
from .camera_guide import GUIDES, draw_guide
from .diagnostics import event, failure
from .markers import Calibration
from .devices import cameras, by_key, read_settings


def selected_camera(root):
    settings = read_settings(root / "settings/camera.json")
    if "id" in settings:
        return by_key(cameras(), settings["id"]).index
    if settings:
        raise ValueError("以前の番号設定を機器に登録し直してください（Camera-Setup.cmd）。")
    return 0  # Existing source checkout with its original calibration.


def device_profile(root, device):
    return root / "settings/cameras" / f"{device.key}.npz"


def calibration_path(root, source):
    if not str(source).isdigit():
        return root / "calibration.npz"
    settings = read_settings(root / "settings/camera.json")
    if not settings and int(source) == 0:
        return root / "calibration.npz"
    device = next((d for d in cameras() if d.index == int(source)), None)
    if device is None:
        raise ValueError("指定したカメラが接続されていません")
    return device_profile(root, device)


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
        name = Path(temp.name)
    try:
        with name.open("wb") as stream:
            writer(stream)
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def setup(root):
    import tkinter as tk
    from tkinter import ttk, messagebox, filedialog
    from PIL import Image, ImageTk

    win = tk.Tk()
    win.title("カメラ選択・キャリブレーション")
    frame = ttk.Frame(win, padding=12)
    frame.pack()
    choice = tk.StringVar()
    options = {}
    message = tk.StringVar(value="カメラ名を選んでプレビューを開いてください。追跡アプリは先に終了してください。")
    camera = None
    active = None
    latest = None
    size = None
    samples = []
    pattern = (9, 6)
    guidance = tk.StringVar()
    ttk.Label(frame,textvariable=guidance,wraplength=640).grid(row=6,columnspan=4,pady=5)
    view = ttk.Label(frame)
    view.grid(row=1, column=0, columnspan=4)
    ttk.Label(frame,text="接続カメラ").grid(row=0,column=0)
    picker = ttk.Combobox(frame,state="readonly",width=36,textvariable=choice)
    picker.grid(row=0,column=1)
    def refresh():
        stop()
        old = choice.get()
        options.clear()
        options.update((d.label(),d) for d in cameras())
        event("camera_list", count=len(options))
        picker.configure(values=list(options))
        saved = read_settings(root/"settings/camera.json").get("id")
        choice.set(old if old in options else next((label for label,d in options.items() if d.key==saved),next(iter(options),"")))
        if not options:
            message.set("カメラが見つかりません。接続後に一覧を更新してください。")
    ttk.Button(frame,text="一覧を更新",command=refresh).grid(row=5,column=0)

    def stop():
        nonlocal camera, active, latest
        if camera is not None:
            camera.release()
        camera = active = latest = None
        view.configure(image="")
        view.image = None
        samples.clear()
        guidance.set("")

    def open_camera():
        nonlocal camera, active
        stop()
        try:
            if choice.get() not in options:
                raise ValueError("カメラを選択してください")
            device = by_key(cameras(),options[choice.get()].key)
            camera = capture(device.index)
            active = device
            event("camera_preview", index=device.index)
            message.set(f"{device.name}：映像を確認してください。")
        except Exception as exc:
            failure("camera_open",exc)
            message.set(str(exc))

    def preview():
        nonlocal size, latest
        if camera is not None:
            ok, image = camera.read()
            if not ok:
                stop()
                message.set("映像を取得できません。接続と番号を確認してください。")
            else:
                size = (image.shape[1], image.shape[0])
                latest = image
                preview_image = cv2.resize(image,(640,round(640*size[1]/size[0])),interpolation=cv2.INTER_AREA)
                step = len(samples)
                hint = draw_guide(preview_image,step)
                title = (f"{step+1}/{len(GUIDES)}  {GUIDES[step][0]}" if step < len(GUIDES)
                         else f"{step}枚取得")
                guidance.set(f"{title}　｜　{hint}")
                rgb = cv2.cvtColor(preview_image,cv2.COLOR_BGR2RGB)
                photo = ImageTk.PhotoImage(Image.fromarray(rgb))
                view.configure(image=photo)
                view.image = photo
        win.after(50,preview)

    def ready():
        if active is None or active.label() != choice.get() or latest is None:
            message.set("選んだ番号のプレビューを開いてください。")
            return False
        return True

    def select():
        if not ready():
            return
        try:
            path = device_profile(root,active)
            if not path.exists():
                raise ValueError("このカメラは未校正です。撮影して校正値を保存してください。")
            Calibration.load(path).for_frame(size)
            atomic_write(root/"settings/camera.json", lambda f:f.write(json.dumps({"id":active.key,"name":active.name}).encode()))
            message.set(f"カメラ {active.name} を選択しました。追跡・配置学習の次回起動時に使用します。")
        except Exception as exc:
            failure("camera_select",exc)
            message.set(str(exc))

    def import_calibration():
        if not ready():
            return
        filename = filedialog.askopenfilename(title="この実機で測定した校正ファイルを選択",
                                              filetypes=[("OpenCV / NumPy", "*.npz")])
        if not filename:
            return
        try:
            cal = Calibration.load(filename)
            K, dist = cal.for_frame(size)
            if messagebox.askyesno("校正値の登録", f"{active.name} [{active.key[:8]}] 用の校正値として登録しますか？"):
                atomic_write(device_profile(root,active),lambda f:np.savez(f,K=K,dist=dist,image_size=size))
                select()
        except Exception as exc:
            failure("camera_import",exc)
            message.set(str(exc))
    ttk.Button(frame,text="校正NPZを読み込む",command=import_calibration).grid(row=5,column=2)
    def sample():
        if not ready():
            return
        gray = cv2.cvtColor(latest,cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(gray,pattern)
        if not ok:
            message.set("全54交点を読み取れません。盤全体が映るようにしてください。")
            return
        corners = cv2.cornerSubPix(gray,corners,(11,11),(-1,-1),(3,30,.001))
        if any(np.mean(np.linalg.norm(corners - old,axis=2)) < .02*min(size) for old in samples):
            message.set("似た構図です。盤の位置・距離・傾きを変えてください。")
            return
        samples.append(corners)
        message.set(f"{len(samples)} 枚取得。画面の中央・四隅で盤を前後左右に傾けて撮影してください。")

    def solve():
        if not ready():
            return
        try:
            rms,K,dist = fit_chessboard(samples,size,pattern,.020)
            event("calibration_fit", samples=len(samples), size=size, rms_px=float(rms))
            if not messagebox.askyesno("校正結果", f"カメラ {active.name}　{size[0]}×{size[1]}　{len(samples)}枚\n再投影 RMS：{rms:.3f} px\nこの結果を保存して使用しますか？"):
                return
            path = device_profile(root,active)
            atomic_write(path,lambda f:np.savez(f,K=K,dist=dist,image_size=size,rms_px=rms))
            select()
        except Exception as exc:
            failure("camera_solve",exc)
            message.set(str(exc))

    ttk.Button(frame,text="プレビューを開く",command=open_camera).grid(row=0,column=2)
    ttk.Button(frame,text="既存の校正で選択",command=select).grid(row=0,column=3)
    ttk.Label(frame,text="校正用チェスボード：10×7マス（内部交点9×6）、1マス20 mm").grid(row=2,columnspan=4,pady=8)
    ttk.Button(frame,text="この構図を撮影",command=sample).grid(row=3,column=1)
    ttk.Button(frame,text="校正・保存",command=solve).grid(row=3,column=2)
    ttk.Label(frame,textvariable=message,wraplength=640).grid(row=4,columnspan=4,pady=10)
    def close():
        stop()
        win.destroy()
    win.protocol("WM_DELETE_WINDOW",close)
    refresh()
    preview()
    win.mainloop()
