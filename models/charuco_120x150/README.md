# ChArUco calibration board, 120 × 150 mm

- OpenCV dictionary: `DICT_4X4_50`
- Board: 6 × 8 chessboard squares, each 18 mm
- ArUco marker length: 13.5 mm; IDs 26–49
- Pattern: 108 × 144 mm, centered on a 120 × 150 mm plate
- Plate thickness: 2.6 mm; top face is flat

Load the white and black STLs **as parts of one object** in Bambu Studio, preserving their common coordinates. Assign white and black AMS filaments. Place the pattern face upward. A 0.4 mm nozzle with 0.2 mm layers gives two layers for the coloured pattern. Use opaque filaments and avoid ironing the pattern.

The A1 mini has a nominal 180 × 180 mm build area. A 120 mm board beside a 30 mm prime tower occupies 150 mm before gaps and edge clearances. Position the tower beside the board and check the sliced preview for tower, brim, and purge clearance before printing.

For camera calibration, use the dimensions **18 mm square length** and **13.5 mm marker length** with the same dictionary and IDs. Regenerate with `python models/build_charuco_board.py`.
