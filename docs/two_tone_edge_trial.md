# 2色領域のエッジ照合試験

`color_template_trial.py --match-mode two_tone` は、録画画像の紫・黄色の筐体領域を白、そこから18画素以内の暗い領域を灰色、それ以外を黒に変換する。CADの事前生成済み色付きテンプレートも、筐体材質を白、ボタン・レール等の暗い材質を灰色に変換する。それぞれのエッジを抽出して距離変換で照合する。CADメッシュは簡略化していない。左右の候補抽出には元画像の色を引き続き使う。結果動画にも照合で使った白・灰色のCAD投影を重ねる。

暗い部分を筐体近くに制限しても、手、服、背景の暗い領域が混ざり得る。横向きや手による遮蔽では筐体の色が少なくなり、白・灰色の領域自体が断片化する。色候補を得られないフレームは、この照合方式でも画像更新できない。

同じ15秒・451フレームの録画を毎フレーム照合した結果。画像更新数は `VISION`、`XY_ONLY`、`COLOR_ONLY` の合計。移動量は出力座標のフレーム間変化であり、真値誤差ではない。

| 方式 | 紫の画像更新 | 黄色の画像更新 | 紫の最大 / 95百分位 | 黄色の最大 / 95百分位 | 後処理時間 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 元画像の色＋エッジ | 441/451 | 451/451 | 24.9 / 7.3mm | 30.0 / 9.3mm | 66.53秒 |
| 白・灰色エッジ | 441/451 | 445/451 | 23.5 / 7.3mm | 26.2 / 8.1mm | 44.40秒 |

この録画では画像更新数は増えなかった。跳びと後処理時間は減ったが、単眼奥行きの推定値は変化した。真値がないため、3D位置の精度向上は確認できない。15秒の録画に44秒以上かかっており実時間処理も未達成。結果動画は `recordings/joycon-test-20261207-005722-color-templates-n1-ekf-twotone.mp4`、領域分けの確認画像は `recordings/two-tone-segmentation.png`。

`--adaptive-color` は別の面積重み試験。元の色＋エッジ照合で、色領域の面積をCAD投影色面積で割った割合に応じて色項の重みを変える。この録画では紫の最大フレーム間移動が24.9mmから129.8mmに悪化し、奥行きも大きく変わったため既定では無効にしている。

```powershell
.\.venv\Scripts\python.exe color_template_trial.py --vision-every-n 1 --match-mode two_tone
.\.venv\Scripts\python.exe color_template_trial.py --vision-every-n 1 --match-mode color
.\.venv\Scripts\python.exe color_template_trial.py --vision-every-n 1 --adaptive-color
```
