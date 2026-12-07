# Joy-Con mesh provenance

- Source: https://github.com/tiansongyu/open-console-cad
- Source file: `site/public/models/switch.glb` (downloaded 2026-12-07)
- SHA-256: `9CD4085815A1CBC8E45039E408C0F42B4489B8B1E3CD787FEF082A117EEE45A3`
- License: repository MIT license, copied in `SOURCE_LICENSE.txt`. See `SOURCE_REFERENCES.md` for the author's model references.
- Extraction: `extract_switch.py` applies the source scene transforms, selects outer shell, controls, rail, shoulder and trigger nodes, and centres each Joy-Con. Source geometry uses metres.
- Extracted bounds: left and right each 35.45 × 102 × 28.4 mm.

The source author states that the models are nonofficial and local dimensions are approximate. The OBJ extraction includes `JoyLBumper`/`JoyRBumper` (L/R) and `JoyLTrigger`/`JoyRTrigger` (ZL/ZR). The original real-time prototype and silhouette-only comparison project only the convex hull of the combined external vertices. The source CAD places the shoulder controls at +Y and front buttons at +Z. The front-view anchor is flipped 180 degrees around camera X so the shoulder is up and buttons face the camera. A previous Z-axis flip put the back toward the camera; shaded rendering exposed that error. The anchor is still not a measured IMU-to-CAD extrinsic calibration. Fit counts are therefore not accuracy measurements.

The offline `imu_guided_match.py` experiment additionally scores projected boundaries of 18 exterior CAD components per side against image edges. These are component hulls, not all triangle edges; hidden part visibility is approximated by view direction and partial occlusion remains unresolved. Run `models/build_feature_edges.py` to rebuild `left_features.npz` and `right_features.npz` from the source GLB.

`tracker/shaded_render.py` renders the source GLB exterior faces with their material albedo and approximate directional lighting. The source shell colors are mapped to the user's purple/yellow Joy-Cons. This shaded render showed that the previous camera-Z half-turn displayed the controller back; the corrected camera-X half-turn displays the front controls. The renderer uses far-to-near triangle painting rather than a precise GPU depth buffer, and the lighting/material colors are approximate. The offline matcher uses the rendered tonal pattern and edges only near front-facing poses.
