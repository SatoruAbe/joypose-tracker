# 30秒の新しい録画と後からの初期化

入力は `recordings/joycon-test-20261207-233746.avi`（901フレーム、30.016秒、動画ヘッダー29.984fps）。左右のIMUはそれぞれ6,609・6,474サンプルあり、映像開始前3.031秒から映像終了まで記録された。**この録画は待機手順を変更する前**のもので、SpaceでIMUソフトウェア基準を開始してから約3秒後に録画を始めた。現在の `record_test.py` は、静止IMU基準用に3秒、その完了後に構える時間をさらに3秒設ける。

0秒にはJoy-Conが写っていないため、最初のフレームを位置・姿勢の初期値に使えない。`optical_only.py --auto-anchor --max-frames 1` は、両方の色付き筐体が縦向きで8フレーム安定する最初の区間からフレーム161（映像時刻5.36秒）を選んだ。光学シルエットのIoUは左0.954、右0.921。`color_template_trial.py` はそれ以前を `WAIT_ANCHOR` としてXYZを出さず、フレーム161から画像・IMU融合を始める。これは初期化のタイミングの改善であり、IoUは姿勢の真値誤差を示さない。

白灰色エッジ・EKFで901フレームを処理した。初期化後740フレームの比較は以下の通り。画像更新には `VISION`、`XY_ONLY`、`COLOR_ONLY`、`REINIT_2D` を含む。最大移動量は連続する出力フレーム間の値で、真値誤差ではない。

| 画像照合の間隔 | 左の画像更新 / `IMU_LOST` | 右の画像更新 / `IMU_LOST` | 左の最大移動量 | 右の最大移動量 | 後処理時間 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 毎3フレーム | 183 / 78 | 112 / 180 | 527mm | 391mm | 44.64秒 |
| 毎フレーム | 537 / 33 | 326 / 55 | 432mm | 173mm | 81.39秒 |

毎フレーム照合でロストと跳びは減ったが、いずれも録画30秒より処理に時間がかかる。横向きや遮蔽後に投影が顔付近へ外れる場面も両方式に残る。したがってこの録画では**初期化は成功したが、継続追跡は不安定**。画像照合を増やすだけでは解決しない。真値の位置・姿勢は測っていない。

```powershell
.\.venv\Scripts\python.exe optical_only.py --recording-stem recordings/joycon-test-20261207-233746 --auto-anchor --max-frames 1
.\.venv\Scripts\python.exe color_template_trial.py --recording-stem recordings/joycon-test-20261207-233746 --vision-every-n 3 --match-mode two_tone
```

結果は `recordings/joycon-test-20261207-233746-color-templates-n3-ekf-twotone.mp4` と `...-n1-ekf-twotone.mp4`、それぞれのCSV・`.metrics.json`。顔付近への誤投影があるため、これらの動画を精度達成の根拠として扱わない。
