# Joy-Con Markerless 6DoF Tracker — optical prototype

## 現行の開発方針：マーカー追跡とiPhoneでのVR表示

**キューブ治具＋Joy-Con IMU版**を追加しました。差し替え後のSolidWorksフォルダーのSTEPを10%で印刷し、[取り付け図と校正・録画手順](docs/cube_marker_imu.md)に従ってマーカーを配置してください。`./run_cube_imu.ps1` でライブ追跡、Spaceから3秒後に15秒の画像・IMU同期録画ができます。画像から位置・姿勢を求め、IMU予測と融合します。CADマッチングは使いません。実治具・Bluetoothでの融合精度は未検証です。

2026-12-08、追跡の主方式をARマーカーへ変更する方針を決定しました。[マーカー追跡・iPhone VR構想書](docs/marker_phone_vr_plan.md)に、頭部と左右Joy-Conの追跡、無料の映像転送候補、iPhoneジャイロの取得方法、SteamVR連携、段階的な検証計画をまとめています。iOSと所有済みのスマホ用ゴーグルを前提とし、iVRyは使用しません。

単体マーカーの認識・位置姿勢表示を実装しました。プロジェクトのPowerShellで `./run_markers.ps1` を実行すると、カメラ映像にID・座標軸、右側にXYZ（mm）・RPY・状態を表示します。黒枠の一辺は既定25mmです。`./run_markers.ps1 -Demo` では実機なしで合成マーカーを確認できます。[使い方・座標系・検証結果](docs/marker_tracker.md)を参照してください。

スマホHMD・SteamVR連携は未実装です。以下はこれまでのマーカーレス実験の実装・検証記録です。

## 色付きCADテンプレート実験ブランチ

黄色4秒・16秒と紫24秒のずれに対し、Bluetoothのまとめ受信によるIMU時刻の乱れと、画像面補正が奥行きまで動かしていた問題を修正しました。録画試験の既定時計は `--imu-clock packet` で、結果名に `-packet-clock` が付きます。[原因・検証・制限](docs/reported_frame_diagnosis_20261208.md)を参照してください。

この `experiment/color-cad-templates` ブランチでは、光源による陰影計算を使わず、左右Joy-Conの材質色または2色化した可視エッジを照合します。現在の既定 `--pose-mode exact` は、実際の3D姿勢でCADを透視投影し、IMUから合計5度以内で姿勢と位置を探索します。照合と表示に同じCAD・カメラ座標系を使います。以前の全周162視点の2Dテンプレート照合は `--pose-mode legacy` で比較できます。直接投影は重く、実時間動作は未達成です。修正内容と検証は [CADと出力姿勢の一致](docs/exact_pose_matching.md) を参照してください。

```powershell
.\.venv\Scripts\python.exe models\build_color_template_bank.py
.\.venv\Scripts\python.exe color_template_trial.py --vision-every-n 1
.\.venv\Scripts\python.exe color_template_trial.py --vision-every-n 1 --position-smoothing
.\.venv\Scripts\python.exe color_template_trial.py --vision-every-n 1 --fusion legacy
.\.venv\Scripts\python.exe color_template_trial.py --vision-every-n 1 --match-mode two_tone
```

事前生成済みの `models/left_color_templates.npz` と `models/right_color_templates.npz` があれば、初回コマンドは不要です。既定の位置融合はEKFで、結果は `recordings/*-color-templates-n1-exact-ekf.mp4` と同名CSV・`.metrics.json` に保存します。`--fusion legacy` で従来の位置フィルターと比較できます。`--position-smoothing` は出力表示だけの追加平滑化です。`--match-mode two_tone` は筐体を白、近接する暗い部分を灰色にしたエッジ照合試験です。方式と制限は [色付きテンプレート方式](docs/color_template_branch.md)、[画像・IMU融合](docs/visual_inertial_fusion.md)、[2色エッジ試験](docs/two_tone_edge_trial.md) を参照してください。

## 可視エッジテンプレートによる録画試験

```powershell
python models/build_visible_edge_bank.py --subdivisions 2 --crease-deg 25
python visible_edge_trial.py --vision-every-n 3
```

左右CADの全三角形から、二面角が25度以上の稜線、外形、部品境界を選びます。全周162視点ずつのテンプレートを事前生成し、手前の面に隠れた線を深度判定で除きます。照合はIMUに近いテンプレートの可視エッジとカメラのエッジだけを使い、陰影・材質色をスコアに使いません。動画には照合で使った同じ線を描画します。録画入力、姿勢計算ワーカー、表示・動画出力は別スレッドです。生成ファイルは `models/*_visible_edges.npz`、結果は `recordings/*-visible-edges-n3.mp4` と同名CSVです。詳細と制限は [可視エッジ方式](docs/visible_edge_templates.md) を参照してください。

この経路は録画再処理の試験版です。カメラ・Bluetooth IMUのライブ入力を使う実時間版、SteamVR出力、位置・姿勢誤差の実測は未完了です。

比較動画は `python visible_edge_trial.py --vision-every-n 1`（毎フレーム画像照合）と `python visible_edge_trial.py --vision-every-n 8`（録画15秒を15秒以内に処理できた間隔）で生成します。各条件の処理時間は同名の `.metrics.json` に保存します。実測の比較は [可視エッジ方式の説明](docs/visible_edge_templates.md) を参照してください。

現在のIMU予測、画像による定期補正、画像照合の間引き、状態表示と実測値は [追跡方式の説明](docs/tracking_architecture.md) を参照してください。

## 手による部分遮蔽とCAD包含

`imu_guided_match.py` は通常、色領域の外周とCAD輪郭を両方向で照合します。通常の照合が失敗し、直前の保持姿勢がある場合は、IMUの姿勢と保持した奥行きでCADを投影し、見えている色領域がCAD輪郭に含まれるかを調べます。包含が成立するときは、CADを色領域へ最小限移動して `PARTIAL` と表示します。`PARTIAL` は画像から3D位置が確定したことを意味しません。結果は `recordings/joycon-test-20261207-005722-shaded-occlusion.mp4` と同名CSVです。

`render_translation_fusion.py` も紫の色領域がCAD投影の内側にあるかを確認します。部分遮蔽では色領域の中心をコントローラー全体の中心として扱わず、奥行き更新を保留して `OCCLUDED` と表示します。結果は `recordings/joycon-test-20261207-005722-shaded-occlusion-fused.mp4` と同名CSVです。

画像と色領域の両方を見失った場合、同スクリプトは最後の画像位置を起点にIMUの姿勢・加速度で推定を継続し、`IMU_LOST` としてXYZ、CAD投影輪郭、座標軸を表示します。ロスト中の輪郭は赤系、軸は淡色です。これは低信頼度の予測であり、IMU単独の平行移動は時間とともにドリフトします。画像から一度も初期位置を得ていない場合、位置は出力できません。`python render_translation_fusion.py` で通常の録画結果を `...-shaded-imu-continuous-fused.mp4` とCSVに保存します。動作確認用の `python render_translation_fusion.py --simulate-loss 5.8 7.0` は指定区間の画像観測を意図的に無視し、結果ファイル名に `-sim-loss` を付けます。CSVの `visual_age_s` は最後の画像補正からの経過秒です。

## 色候補と遮蔽時の表示

紫のBGR差分閾値は `(40, 24, 3)` です。色候補の外接矩形を20px広げたROIだけからCAD照合用の画像エッジを取得します。このROIは見えている色の周囲を探索するためのもので、CAD全体をその内側に収める制約ではありません。遮蔽時には見えている色輪郭がCAD投影の内側にあるかを評価します。色領域の中心をコントローラー全体の中心とはみなしません。

同じ451フレームの録画では紫の色候補が442フレームありました。通常のCAD照合 `FIT` は左421・右441フレーム、右の包含フォールバック `PARTIAL` は6フレームです。紫側の融合表示は `OCCLUDED` 229フレーム、色輪郭のみの `COLOR_2D` 22フレーム、色が不明瞭な `COLOR_UNCERTAIN` 10フレームでした。これらは状態の数であり、位置・奥行き・姿勢の正解率ではありません。

```powershell
.\.venv\Scripts\python.exe imu_guided_match.py
.\.venv\Scripts\python.exe render_translation_fusion.py
```

## CAD部品エッジを使う録画試験

### 画面内探索を固定100mmにした比較

現在の `imu_guided_match.py` は、前回の画像位置・速度と重力を引いたIMU加速度から次の画像内中心を予測し、候補探索半径を物理距離換算で固定100mmにします。加速度と経過時間は半径を変えません。`render_translation_fusion.py` は画像面の位置更新を固定100mm以内とし、奥行き更新は予測との差25mm以内だけ採用します。範囲外の奥行きは更新せず `XY_ONLY` にします。追跡喪失後に色とCADの候補が3フレーム連続で整合した場合は画像面のみ再取得し、`REINIT_2D` と表示します。この再取得は3D位置の正解判定ではありません。現在の結果は `recordings/joycon-test-20261207-005722-shaded-occlusion.mp4` と `...-shaded-occlusion-fused.mp4` です。これは相対移動の制限であり、最初の奥行きの誤差を補正するものではありません。

以前の同じ451フレームの比較では、CAD照合の成立数が10〜25mm設定の左403・右429から、固定100mm設定の左422・右445になりました。これらは照合・追跡状態の数で、位置精度の実測値ではありません。生のCAD推定では奥行きが大きく外れるフレームが残り、`XY_ONLY` 中のZは保持値です。

`models/build_feature_edges.py` はダウンロードしたJoy-Con CADからボタン、スティック、LR/ZL/ZR、レール、継ぎ目などの**部品境界**を左右別にキャッシュします。三角形メッシュ内部の分割線は実機に見えないので使いません。`imu_guided_match.py` は候補領域の外周に加え、視点から見える部品境界と画像のCannyエッジの距離をロバスト損失で最小化します。正面付近ではCADの材質と面法線から陰影画像を描画し、エッジと明暗を使って画面内位置を微調整します。回転はIMU予測から5度以内、候補探索半径は固定100mmです。

```powershell
.\.venv\Scripts\python.exe models\build_feature_edges.py
.\.venv\Scripts\python.exe imu_guided_match.py
```

前回の広い探索範囲での結果は `recordings/joycon-test-20261207-005722-shaded-match.mp4` とCSVです。動画の緑線が投影した部品境界、水色が外周です。`shading_trial.py` は正面フレームでZ軸180度とX軸180度の陰影付き描画を比較します。Z軸回転では背面がカメラ側になってボタンが消えるため、X軸回転を正面基準に使います。部品境界は3D頂点の投影凸包による近似で、手による遮蔽やCADと実機の形状差を完全には扱えません。陰影モデルの照明は近似です。これは録画のオフライン試験であり、20ms以内の実時間動作は検証していません。

## IMU姿勢±5度の録画試験

`imu_guided_match.py` は `recordings/joycon-test-20261207-005722` の映像、フレーム時刻、左右IMU記録を再処理します。冒頭フレームの光学姿勢を基準としてジャイロの相対回転をカメラ座標へ合わせ、CAD輪郭の回転最適化をIMU予測から**角距離5度以内**に制限します。位置候補には前回の画像位置・速度と重力を引いた加速度から求める短時間の探索範囲を使います。

```powershell
.\.venv\Scripts\python.exe imu_guided_match.py
```

以前の外形のみの結果は `recordings/joycon-test-20261207-005722-imu-5deg-lr-anchor.mp4` と同名のCSVです。この以前の試験ではZ軸180度回転で上端を合わせていましたが、陰影描画で背面がカメラ側になることが判明しました。新しい陰影試験ではX軸180度回転を使用しています。画面のFIT率は輪郭IoUが0.50以上になったフレームの割合で、正しい6DoFの検出率ではありません。IMU軸・スケールとカメラ遅延の実測較正は未完了です。

`render_translation_fusion.py` は同じ録画に対し、重力を引いたIMU加速度で平行移動を予測し、CAD照合の位置が急に跳ぶ場合は採用しない試験です。`VISION` はXYZを画像で補正、`XY_ONLY` は画像上の位置のみ補正して奥行きを保留、`PRED` は画像補正から0.25秒以内のIMU予測、`IMU_LOST` はそれ以降の低信頼度なIMU予測を意味します。`LOST` は最初の画像位置が未取得で出力できない状態です。`XY_ONLY` と `IMU_LOST` 中の投影は保持した奥行きやIMU積分による参考表示で、正確な3D位置を保証しません。IMU加速度の単独積分はバイアスで時間とともにドリフトします。

以前の広い探索試験では `MotionGate(min_radius_m=.01, max_radius_m=.3, accel_radius_gain_s2=.045)` を使用しました。現在は最小値と最大値をともに100mmにして固定しています。中心予測には加速度を0.3倍で使用し、0.35秒以上輪郭一致がなければ候補探索の位置制限を解除します。画面には候補探索半径を `ROI xx mm` と表示します。加速度が小さくても速度が大きい等速運動には現在の速度予測が必要です。

## 録画とIMUの試験結果

`fusion_trial.py` は録画済みの映像と左右のIMU CSVを使う試験コードです。ダウンロードした公開CADの左右Joy-Con部品を `models/extract_switch.py` で抽出し、`--left-model models/left.obj --right-model models/right.obj --scale 1` で試せます。モデルの出典、ライセンス、寸法と制限は [models/SOURCE.md](models/SOURCE.md) を参照してください。現在の照合は外形の凸包だけです。ボタンやレールの内部輪郭、視点ごとの可視面は評価していません。IMUからCAD座標への変換も実測較正していないため、輪郭照合成立数は位置・姿勢の正解率ではありません。

`tracker/motion_gate.py` は直近の画像上の位置・速度とIMU加速度で次フレームの探索中心・半径を求めます。重力の基準は録画の最初の約1秒から推定し、加速度の影響は0.3倍に制限しています。光学追跡を0.35秒以上失ったら探索制限を解除します。初期加速度バイアス、IMUとCADの外部較正、カメラとIMUの通信遅延は未検証です。最新録画でこの制限を適用した輪郭照合成立数は左305、右312で、制限なしの左307、右313を上回りませんでした。

Windows 11向けの段階的な検証用実装です。現段階は固定カメラ、HSV候補抽出、OBJ/STL読み込み、モデル輪郭の局所フィット、録画IMUを使った探索制限までです。実時間のセンサー融合、SteamVR、輪郭LUT、方向付きChamfer、可視部位の重み付けは未実装です。性能目標は実測していません。

現在のLogi C270は公称720p/30fpsで、60fps入力の目標には対応しません。実測ではDirectShowの720p入力は約7.5fps、Windows Media Foundationでは約29.7fpsだったため、カメラの既定バックエンドを `msmf`、要求FPSを30に設定しました。OpenCVが返す設定FPSは実測FPSではありません。

対象のJoy-Conは、提供画像にある左が紫、右が黄／橙の配色です。HSVの初期範囲はこの配色に変更しています。画像内のストラップと黒いボタンは色候補から外します。実際の照明・カメラでHSV登録をやり直してください。

## 構築

PowerShellで `./setup.ps1 -RunTests` を実行します。仮想環境は `.venv` に作成します。カメラのチェスボード画像を5枚以上撮影してから、実際の内角数と一辺の寸法を `tracker/camera.py` の既定値（9×6、25 mm）に合わせます。校正例:

## Bluetooth接続の確認

Windowsの「設定 → Bluetoothとデバイス」で左右のJoy-Conをペアリングしてから、次を実行します。カメラ較正は不要です。

```powershell
.\.venv\Scripts\python.exe devices.py
```

紫の左と黄／橙の右を別々に表示します。`HID OPEN` は対象のHIDデバイスを開閉できた状態、`DETECTED` は列挙されたが開けない状態、`NOT FOUND` は見つからない状態です。2秒ごとに更新し、`q` で閉じます。**HID OPENはIMUストリーム取得を意味しません。** Nintendo VID 0x057E、Joy-Con L/R PID 0x2006/0x2007を対象にしています。互換品でIDが異なる場合は検出されません。検出処理は読み取り専用で、デバイス設定変更やペアリング操作は行いません。

### カメラ追跡

カメラ接続と紫／黄の色候補だけを確認する場合は、較正前でも次を実行できます。`q`で終了します。色候補の枠は6DoF推定結果ではありません。

```powershell
.\.venv\Scripts\python.exe preview.py --source 0
```

「Yellow HSV settings」のスライダーで黄色の色相・彩度・明るさの上下限を変更できます。誤検出を減らすには `Saturation min` または `Value min` を上げてください。検出が消える場合は戻してください。`s` で `settings.json` に保存します。
黄色の彩度下限の初期値は190です。最初の実機録画107フレームで、彩度下限160では88フレームに黄色候補が複数あり、180では16フレーム、190では10フレームに減りました。190でも全107フレームに黄色候補が残りました。この録画の照明条件に合わせた値であり、位置・姿勢精度の測定ではありません。プレビュー終了時にも設定を保存します。

テスト用動画は `python record_test.py` で録画できます。左右のIMUが `LIVE` のときにプレビューでSpaceを押すと、古いIMUサンプルを破棄してソフトウェア基準用の静止サンプルを3秒取得します。画面に `RESET DONE` が出てからさらに3秒待ち、その間に両方のJoy-Conのボタン面をカメラに向けます。その後30秒間録画します。待機中のIMUデータは負の時刻で `.imu.csv` に残し、最初の静止3秒だけをジャイロのオフセット推定に利用します。`.recording.json` に各段階の時間とサンプル数を記録します。これはJoy-Con本体の工場校正を変更する操作ではありません。`q` は録画前なら中止、録画中ならその時点まで保存です。`v` はIMUなしの映像のみ録画です。録画ファイルはGit管理から除外しています。

新しい録画を照合するときは、保存されたファイル名の `.avi` を除いた部分を両コマンドに指定します。`--auto-anchor` は最初の12秒から、両方の色付き筐体が正面向きに安定して映るフレームを探します。そこを画像・IMU融合の初期位置とし、前のフレームは `WAIT_ANCHOR` と表示してXYZを出しません。正面が見つからない場合は録画条件を見直します。

```powershell
.\.venv\Scripts\python.exe optical_only.py --recording-stem recordings/joycon-test-YYYYMMDD-HHMMSS --auto-anchor --max-frames 1
.\.venv\Scripts\python.exe color_template_trial.py --recording-stem recordings/joycon-test-YYYYMMDD-HHMMSS --vision-every-n 1 --match-mode two_tone
```
プレビューに `LOW LIGHT` が出た場合は照明を明るくしてから撮影してください。実際に暗い録画では彩度の強い黄色が失われ、単純な閾値緩和は背景の誤検出を増やしました。

IMUとCADの向きを較正するための録画には `python record_test.py --guided-calibration` を使います。両手にJoy-Conを持ち、画面表示に従って「ボタン面をカメラへ」「肩ボタンのある上端をカメラへ」「レール側をカメラへ」「ボタン面を反対へ」「ボタン面をカメラへ」の順に向けます。各段階5秒のうち最初の2秒で向きを変え、残り3秒は止めて保持します。保持時間帯を `.poses.csv` に保存します。照明を十分に確保してください。現在の座標軸付き試験動画は姿勢の外部較正がないため、回転を `ROT UNCAL` と表示します。

```powershell
.\.venv\Scripts\python.exe app.py --calibrate 'calibration-images\*.png'
.\.venv\Scripts\python.exe app.py --source 0 --model 'models\verified.obj' --model-scale 0.001
```

`--model-scale` はモデルの1単位を何メートルとみなすか指定します。mmなら0.001です。モデルを省略すると、35×105×25 mmの**仮の直方体**を使います。これはJoy-Conの実輪郭でも検証済み寸法でもありません。使用するCADモデルの実寸、原点、軸向き、配布ライセンスを利用者が確認し、必要に応じて事前に正規化してください。アプリはモデルを原点中心と仮定しません。

左右別のモデルには `--left-model` と `--right-model` を使います。現状の観測マスクは**色付き部分だけ**なので、筐体全体のCAD輪郭をそのまま合わせると系統誤差が出ます。正しい実験には色付きカバー領域の形状モデル、または黒い側面を含めた分割マスクが必要です。提供画像だけでは実寸・奥行き・裏面形状を確定できません。

`q` で終了、`s` で設定保存。画面中央40×40 pxにJoy-Con単色部を置き、`1` または `2` で左／右のHSV範囲を登録・保存します。GUIのスライダーで色相、最小領域面積、最適化回数、筐体重みを変更できます。彩度・明度、カメラ入力設定、その他の重みは `settings.json` を編集します。現在の部位重み設定は将来のマッチャー用の保存項目で、計算には反映されません。録画動画も `--source` に指定できます。

較正ファイルが無い場合は推定を開始しません。実カメラと動画は撮影時と同じ解像度・レンズ設定の較正が必要です。画面のRPYはモデル→カメラ回転のXYZオイラー角です。カメラ座標はX右、Y下、Z前、単位mです。

## 検証

`python -m pytest -q` でHSV抽出と、既知姿勢からレンダリングした合成輪郭の位置推定を検証します。合成テストは初期値が真値に近い静止条件のみを対象とします。遮蔽、照明、動き、レンズ誤差、対称性による曖昧さ、実機精度は評価していません。

詳細は [設計](docs/design.md) を参照してください。


Joy-Con本体中央の表示（CAD取付補正・画像姿勢・自動IMU軸合わせ）は [仕様と操作](docs/joycon_marker_position.md) を参照。`./run_cube_imu.ps1` で起動し、B静止校正後にマーカーを見せる。
