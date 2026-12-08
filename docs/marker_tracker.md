# ARマーカー認識・位置姿勢表示

2026-12-08。マーカー方式の最初の実装。固定カメラから各マーカーの位置・姿勢を算出する。CAD、HSV、IMU、SteamVRはこの経路では使用しない。

## 起動

プロジェクトフォルダーのPowerShellで実行する。

```powershell
./run_markers.ps1
```

カメラ0をMSMF・1280×720・30fps設定で開き、認識画面を表示する。設定FPSは実入力の保証ではない。画面に表示するloop FPSは読み取りと認識ワーカーの実行周期であり、画像センサーの露光周期ではない。終了は画面を選んで `Q` / `Esc` またはウィンドウの×。`S` で注釈付き画像を `recordings/` に保存する。

ラッパーは観測CSVと設定・処理時間の `.metrics.json` を `recordings/marker-日時.*` に保存する。カメラの元動画は録画しない。CSV・画像はローカル保存のみ。

黒枠の実測寸法が異なる場合：

```powershell
./run_markers.ps1 -MarkerMm 24.8
```

別のカメラ番号は `-Source 1`。別バックエンドを試す場合はPythonを直接実行する。

```powershell
.\.venv\Scripts\python.exe marker_tracker.py --source 0 --backend dshow
```

環境は既存の `.venv` を使用する。OpenCV 4.14.0で動作確認した。新規環境は既存の `setup.ps1` で準備でき、別のArUcoパッケージは追加していない。

## マーカーの条件

- 辞書：`DICT_4X4_50`、黒枠1セル。
- 左：ID 11〜15、右：ID 21〜25。
- 既定の黒枠外周は **25×25mm**。白い台座30mmを入力しない。
- IDごとに独立して位置・姿勢を算出する。L/R表記はIDの分類であり、Joy-Conの握り位置への変換ではない。
- 別IDは `--ids 0 1 2` のように明示して許可する。辞書は固定なので別辞書のマーカーは対象外。

実物の黒枠を測って寸法を合わせる。同じIDの印刷物を同時に複数見せると区別できないため、`DUPLICATE_ID` として姿勢採用を停止する。裏面に刻印した数字はArUcoの認識対象ではない。白黒模様のある面を見せる。

## 表示と座標系

カメラ画像上にID枠、基準コーナー（紫）、XYZ軸を表示する。右側にマーカーごとのXYZ mm、Roll/Pitch/Yaw度、再投影誤差px、最も短い辺の画素数を表示する。

| 表示 | 意味 |
|---|---|
| XYZ | カメラから見たマーカー中心。X右、Y下、Z前。Zは光軸方向の奥行きで、直線距離ではない |
| マーカー原点 | 印刷された黒枠の中心。白い台座やJoy-Conの中心ではない |
| 軸 | マーカーのX赤・Y緑・Z青。模様が正立した状態でX右、Y上、Zは印刷面から外へ |
| RPY | マーカーからカメラへの回転。`R = Rz(yaw) Ry(pitch) Rx(roll)`。正面向きでRollが約±180度になるのは座標定義による |
| Error | 四隅の再投影残差のRMS。位置精度mmや認識正解率ではない |
| min side | 四辺の最小長。既定20px未満は姿勢を採用しない |

RPYには±180度での表示折り返しと特異姿勢がある。連続姿勢を扱う場合はCSVのクォータニオン `qx,qy,qz,qw` を使用する。

| 状態 | 動作 |
|---|---|
| TRACKED（緑） | 品質条件を通過した光学姿勢。物理精度が保証されたという意味ではない |
| AMBIGUOUS（黄） | 近い再投影誤差の別姿勢候補あり。参考軸を描くが `pose_valid=0` |
| TOO_SMALL | IDは読めたが、辺が短すぎる。軸なし |
| HIGH_ERROR / NO_POSE | 再投影誤差が大きい／有効解なし。軸なし |
| UNKNOWN_ID | 許可リスト外。枠のみ |
| DUPLICATE_ID | 同じIDが複数存在。姿勢採用なし |
| LOST | 一度検出したIDが現在見えない。古い位置・軸を現在の推定として表示しない |

この段階ではIMUを接続しないため、遮蔽中の位置姿勢予測は行わない。従来のマーカーレス実験のIMU_LOST表示とは異なる。

## カメラ校正

既存の `calibration.npz` の `K` と `dist` を使う。現在のファイルには撮影解像度のメタデータがないため、従来の入力設定と同じ1280×720を仮定し、起動ログと画面に `CALIB SIZE ASSUMED 1280x720` を表示する。校正対象カメラとレンズ設定が一致していることは別途確認が必要。

新しい校正ファイルは `K`、`dist`、`image_size=[幅,高さ]` を持つNPZとする。メタデータのないファイルの元解像度が分かっている場合は `--calibration-size 1280 720` などで指定できる。

入力画像の解像度が校正と違う場合は停止する。同じ画角の画像を縦横同倍率で縮小した場合のみ `--allow-calibration-resize` で内部行列を拡縮する。カメラモード変更によるクロップ・画角変更の代わりには使わない。歪み補正済み画像には、その画像に対応する内部行列とゼロ歪みを使用する。

校正がない場合は、仮の焦点距離で実物の距離を表示しない。カメラ不要の `--demo` は既知の合成カメラを使う別経路。

## 処理の構成

`tracker/markers.py` が検出・単体姿勢推定を担当し、`marker_tracker.py` のワーカーがカメラ読み取りと認識を実行する。OpenCVのGUI描画はメインスレッド。最新結果だけを受け渡し、表示が遅れた際に古い結果を蓄積しない。CSVはワーカー側で全処理フレーム分を保存する。

検出はArUcoとサブピクセル角点補正、姿勢はIPPE_SQUAREの複数候補を評価する。全角点がカメラ前方にあり、印刷面がカメラ側を向く解だけを残す。完全正面の数値特異条件で有効なIPPE解がない場合、反復PnPへフォールバックする。[OpenCV ArUco説明](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html)、[PnP説明](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)

再投影誤差は既定2px以下。二候補の誤差差が0.25px未満で回転差が10度を超える場合は `AMBIGUOUS`。直近0.25秒以内の同一ID姿勢を表示候補の選択に利用するが、曖昧さの判定は解除しない。これらは暫定品質閾値であり、統計的な正解確率ではない。

カメラの時刻はホスト側の読み取り完了時刻（相対秒）。露光時刻ではない。動画入力はフレーム番号／動画FPSによるCFR時刻の推定なので、可変フレームレート素材やIMU同期にはそのまま使わない。CSVの `time_basis` で区別する。

## 実機なし・録画での検証

15秒の実写試験は、他のカメラ利用プログラムを終了して次を実行する。カメラの初期化後に5秒カウントし、元動画（MJPEG AVI）と各フレームのホスト読み取り時刻を保存する。録画終了後に全フレームを再解析し、軸付きMP4・観測CSV・集計JSONを生成する。

```powershell
.\.venv\Scripts\python.exe record_marker_trial.py --seconds 15 --countdown 5
# 同じ素材の再解析（隣接する .timestamps.json が必要）
.\.venv\Scripts\python.exe record_marker_trial.py --analyze recordings/marker-trial-日時.avi
```

評価の分母は画面外の時間も含む全フレーム。`detection_pct` はID検出率、`accepted_pct` は `TRACKED` の割合で、正解率ではない。隣接する採用フレーム間で20mmまたは20度を超える変化を確認候補として抽出するが、本物の動作も含まれるため誤検出とは断定しない。喪失・曖昧状態を挟む区間はこの隣接変化から除外する。絶対精度には別途真値が必要。

軸付き動画は実測平均FPSを使う固定フレームレートの確認映像であり、個々の入力間隔の揺れはタイムスタンプJSONで確認する。元AVIのヘッダーは30fpsなので、元動画の再生時間と実際の録画時間がわずかに異なる場合がある。

```powershell
# 動く合成マーカーの表示
./run_markers.ps1 -Demo

# GUIを出さず5フレーム処理し、CSV・設定・最終画像を保存
.\.venv\Scripts\python.exe marker_tracker.py --demo --no-display --frames 5 --csv recordings/marker-demo.csv --snapshot recordings/marker-demo.png

# マーカーを写した動画／静止画を処理
.\.venv\Scripts\python.exe marker_tracker.py --source recordings/markers.mp4 --csv recordings/marker-replay.csv
.\.venv\Scripts\python.exe marker_tracker.py --source recordings/markers.png --no-display --snapshot recordings/marker-still-result.png

# 検証コード
.\.venv\Scripts\python.exe -m pytest tests/test_markers.py -q
```

静止画・動画は校正と同じ画角・解像度の素材を使う。表示再生は処理速度で進むため、元動画の実時間再生ではない。EOFまたは指定フレーム数で終了する。

2026-12-08の検証：新規22件、既存を合わせて94件通過。合成画像の2ID・4時点と90度刻み回転の試験では、位置誤差5mm未満・姿勢誤差3度未満を確認した。歪みあり／なしの理想角点、完全正面の数値特異条件、25mmと30mmの寸法取り違えによる1.2倍の距離誤差、遮蔽、重複ID、平面姿勢の曖昧さ、校正解像度不一致、CLIの保存処理も検証した。

合成マーカー2枚の20フレームGUI試験では、認識＋姿勢計算の中央値約3.83ms、p95約4.72msだった。これは合成入力・このPCでの短い試験であり、実カメラの露光・読み取り・表示を含む総遅延ではない。

実カメラ0のMSMF入力で1280×720の15フレーム取得を確認した。この確認区間では登録マーカーは未検出のため、実物の認識成功を確認した試験ではない。

その後のライブ起動で、実物の左ID 11と右ID 21がともに `TRACKED` となり、位置・姿勢を出力することを確認した。記録は `recordings/marker-live-20261208-215059.csv`。これは認識・姿勢出力の動作確認であり、既知の真値との精度比較ではない。

実物の印刷品質、校正の正しさ、距離・視角・照明ごとの位置姿勢精度は未検証。25mmマーカーの遠距離・真横・手による遮蔽では検出や姿勢推定が難しくなる。多面固定具による剛体推定、IMU融合、スマホVR接続は次の段階。
