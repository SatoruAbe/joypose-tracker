"""Camera selection and chessboard calibration for the portable Windows app."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from .camera import capture, fit_chessboard
from .image_controls import CONTROLS, apply_controls, load_controls, profile_path
from .charuco_plate import CharucoPlate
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
    labels = {"chessboard": "チェスボード（10×7マス、20 mm）", "charuco": "ChArUco（120×150 mm、ID 26–49）"}
    saved_board = read_settings(root/"settings/camera.json").get("board", "chessboard")
    board_choice = tk.StringVar(value=labels.get(saved_board, labels["chessboard"]))
    plate = CharucoPlate()
    outlines = []

    def is_charuco():
        return board_choice.get() == labels["charuco"]

    def change_board(*_):
        samples.clear()
        outlines.clear()
        message.set("選択したボードで撮影を開始してください。")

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
        outlines.clear()
        guidance.set("")
        for key in entries:
            entries[key].set("")
            readings[key].set("")
        edited.clear()
        selected.clear()

    panel = ttk.LabelFrame(frame, text="カメラ画質（空欄は指定なし、数値は機種依存）")
    panel.grid(row=7, columnspan=4, sticky="ew")
    entries = {}
    readings = {}
    edited = set()
    selected = {}
    for col,(key,(label,prop)) in enumerate(CONTROLS.items()):
        entries[key] = tk.StringVar()
        entries[key].trace_add("write", lambda *_, key=key: edited.add(key))
        readings[key] = tk.StringVar()
        ttk.Label(panel,text=label).grid(row=0,column=col)
        ttk.Entry(panel,textvariable=entries[key],width=12).grid(row=1,column=col)
        ttk.Label(panel,textvariable=readings[key]).grid(row=2,column=col)

    def read_values(skip=()):
        for key,(_,prop) in CONTROLS.items():
            actual = camera.get(prop)
            display = f"{actual:g}" if np.isfinite(actual) else ""
            readings[key].set(f"読取値 {display or '不明'}")
            if key not in skip:
                entries[key].set(display)
                edited.discard(key)

    def adjust(save=False):
        if not ready():
            return
        try:
            values = {k:float(entries[k].get()) for k in edited if entries[k].get().strip()}
            for k in edited - values.keys():
                selected.pop(k,None)
            accepted, rejected = apply_controls(camera,values)
            selected.update(accepted)
            read_values({key for key,(label,_) in CONTROLS.items() if label in rejected})
            if rejected:
                message.set("設定を拒否した項目：" + "、".join(rejected) + "。値を変更するか空欄にしてください。")
                return
            if save:
                atomic_write(profile_path(root,active),lambda f:f.write(json.dumps(selected).encode()))
            message.set("このカメラに保存しました。" if save else "映像と読取値を確認してください。")
        except (ValueError,OSError,cv2.error) as exc:
            message.set(str(exc))

    ttk.Button(panel,text="映像で試す",command=adjust).grid(row=3,column=0,columnspan=2)
    ttk.Button(panel,text="適用して保存",command=lambda:adjust(True)).grid(row=3,column=2,columnspan=2)

    def open_camera():
        nonlocal camera, active
        stop()
        try:
            if choice.get() not in options:
                raise ValueError("カメラを選択してください")
            device = by_key(cameras(),options[choice.get()].key)
            camera = capture(device.index)
            saved = load_controls(root,device)
            if not camera.read()[0]:
                raise ValueError("カメラ画像を取得できません")
            accepted, rejected = apply_controls(camera,saved)
            selected.update(accepted)
            read_values()
            active = device
            event("camera_preview", index=device.index)
            message.set("未対応：" + "、".join(rejected) if rejected else f"{device.name}：映像を確認してください。")
        except Exception as exc:
            stop()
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
                hint = draw_guide(preview_image,step,plate if is_charuco() else None)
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
            atomic_write(root/"settings/camera.json", lambda f:f.write(json.dumps({"id":active.key,"name":active.name,"board":"charuco" if is_charuco() else "chessboard"}).encode()))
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
        if is_charuco():
            observation = plate.observe(gray)
            if observation is None:
                message.set("ChArUco交点が不足しています。盤を大きく、鮮明に映してください。")
                return
            objects, corners = observation
            H, _ = cv2.findHomography(objects[:, :2], corners)
            if H is None:
                message.set("盤の向きを変えてください。")
                return
            boundary = cv2.perspectiveTransform(np.float32([[[0,0],[.108,0],[.108,.144],[0,.144]]]), H)[0]
        else:
            ok, corners = cv2.findChessboardCorners(gray,pattern)
            if not ok:
                message.set("全54交点を読み取れません。盤全体が映るようにしてください。")
                return
            corners = cv2.cornerSubPix(gray,corners,(11,11),(-1,-1),(3,30,.001))
            boundary = corners.reshape(-1,2)
        if any(np.mean(np.linalg.norm(boundary - old,axis=1)) < .02*min(size) for old in outlines):
            message.set("似た構図です。盤の位置・距離・傾きを変えてください。")
            return
        outlines.append(boundary)
        samples.append(observation if is_charuco() else corners)
        message.set(f"{len(samples)} 枚取得。画面の中央・四隅で盤を前後左右に傾けて撮影してください。")

    def solve():
        if not ready():
            return
        try:
            if is_charuco():
                if len(samples) < 5:
                    raise ValueError("異なる構図を5枚以上撮影してください")
                objects, pixels = zip(*samples)
                rms,K,dist,_,_ = cv2.calibrateCamera(objects,pixels,size,None,None)
                if not all(np.isfinite(v).all() for v in (rms,K,dist)):
                    raise ValueError("校正に失敗しました。構図を変えてください。")
            else:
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
    ttk.Label(frame,text="校正ボード").grid(row=2,column=0)
    boards = ttk.Combobox(frame,state="readonly",values=list(labels.values()),textvariable=board_choice,width=38)
    boards.grid(row=2,column=1,columnspan=2,pady=8)
    boards.bind("<<ComboboxSelected>>",change_board)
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
