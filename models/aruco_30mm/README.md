# 30 mm ArUco markers

Dictionary: **DICT_4X4_50**, with one black border cell. Headset IDs: **1–3**; left IDs: **11–15**; right IDs: **21–25**. The black marker frame is **25 × 25 mm**, centered on a **30 × 30 mm** white plate. The white margin is 2.5 mm on each side. There is no tab. The top face is flat, with black and white regions both at **2.6 mm** height. The ID is recessed **0.4 mm** into the white underside, without a separate colour. The 5 × 7 pixel digits have 0.5 mm strokes for the 0.4 mm nozzle.

For each marker, import the matching `_white.stl` and `_black.stl` into Bambu Studio **as parts of one object**. Keep their common coordinates, assign white and black AMS filaments, and place the patterned face upward. Do not auto-arrange the two parts independently. Use the 0.4 mm nozzle and 0.2 mm layers (two black pattern layers). A dark, opaque black and a light, opaque white give the best camera contrast.

The front and back PNG files are reference previews; the back preview shades the recessed ID for visibility. Regenerate everything with `python models/build_aruco_markers.py` from the project root.
