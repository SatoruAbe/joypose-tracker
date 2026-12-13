"""Compact Japanese status panel for the live SteamVR preview on Windows."""
from functools import lru_cache
from pathlib import Path
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache(maxsize=8)
def font(size, bold=False):
    path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    return ImageFont.truetype(str(path / ("meiryob.ttc" if bold else "meiryo.ttc")), size)


def hand_status(pose):
    valid = pose.get("joycon_position_valid") and pose["rotation_valid"]
    if not valid:
        state = "マーカー待ち"
    elif pose.get("visual_age_s", 0) >= .1:
        state = "予測中"
    else:
        state = "追跡中"
    sensor = "ジャイロ併用" if pose.get("imu_role") == "FUSED" else "軸を学習中"
    return state, sensor if pose["imu_live"] else "IMU未接続"


def panel(item):
    alignment = item["alignment"]
    hands = tuple(hand_status(item["poses"][s]) for s in ("left", "right"))
    message = item.get("message", "")
    if message.startswith("RECORD IN "):
        action = "録画開始まで " + message.split()[-1].replace("s", " 秒")
    elif message.startswith("RECORDING"):
        action = "録画中 " + message[9:].replace("s", " 秒")
    elif message.startswith("HOLD BOTH STILL"):
        action = "校正中：左右を静止させてください"
    elif message.startswith("CALIBRATION FAILED"):
        action = "校正失敗：IMUを確認して B で再試行"
    elif message.startswith("Recording needs"):
        action = "録画には左右のIMU接続が必要です"
    elif message.startswith("Press B"):
        action = "録画前に B を押して3秒間静止"
    elif message.startswith("SAVED"):
        action = "録画を保存しました"
    elif not alignment.startswith("Room aligned"):
        action = ("iPhoneのiVRyを起動してください" if "HMD" in alignment or "SteamVR" in alignment
                  else "ゴーグルのマーカーをカメラに向けて静止")
    elif any(s == "マーカー待ち" for s, _ in hands):
        action = "Joy-Conのマーカーをカメラに向けてください"
    elif any(s == "軸を学習中" for _, s in hands):
        action = "Joy-Conを縦・横にゆっくり回してください"
    else:
        action = "手を動かして位置と向きを確認できます"
    return render_panel(hands, alignment.startswith("Room aligned"), action)


@lru_cache(maxsize=24)
def render_panel(hands, aligned, action):
    image = Image.new("RGB", (520, 720), "#142128")
    draw = ImageDraw.Draw(image)
    def label(x, y, value, size=21, color="#edf4f4", bold=False):
        draw.text((x, y), value, font=font(size, bold), fill=color)
    label(24, 17, "Joy-Con トラッカー", 30, bold=True)
    label(25, 72, "iVRy 位置合わせ  ·  " + ("完了" if aligned else "待機中"), 21,
          "#88debd" if aligned else "#ffd391")
    draw.rounded_rectangle((18, 119, 502, 179), 8, fill="#263b44")
    label(30, 133, action, 19)
    for i, ((state, sensor), name, tint) in enumerate(zip(hands, ("左手", "右手"), ("#dcafff", "#ffda78"))):
        y = 215 + 88*i
        label(24, y, name, 24, tint, True)
        label(129, y, state, 24)
        label(302, y+2, sensor, 19)
    draw.line((24, 402, 496, 402), fill="#4c6068")
    label(24, 425, "システムボタン", 21, bold=True)
    label(24, 464, "左手  −（マイナス）     右手  ＋（プラス）", 20)
    label(24, 534, "プレビューの操作", 21, bold=True)
    label(24, 579, "V   位置合わせ        B   IMU静止校正", 20)
    label(24, 623, "Space   録画           D   詳細表示", 20)
    label(24, 666, "Q   終了", 20)
    return np.asarray(image)[:, :, ::-1]
