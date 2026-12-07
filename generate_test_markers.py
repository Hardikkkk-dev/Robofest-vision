#!/usr/bin/env python3
"""Generates test AprilTags (36h11 IDs 0-3) and arrows into ./test_markers/"""

import os
import cv2
import numpy as np

os.makedirs("test_markers", exist_ok=True)

# 1. Generate AprilTag 36h11 IDs 0..3 with white quiet-zone border
tag_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
labels = {0: "STOP", 1: "LEFT", 2: "RIGHT", 3: "STRAIGHT"}
for tag_id, cmd in labels.items():
    marker = cv2.aruco.generateImageMarker(tag_dict, tag_id, 300, borderBits=1)
    padded = cv2.copyMakeBorder(marker, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    cv2.imwrite(f"test_markers/apriltag_36h11_id{tag_id}_{cmd}.png", padded)

# 2. Generate clean RIGHT, LEFT, STRAIGHT arrows (filled and outlined)
base_right = np.array(
    [[420, 200], [280, 90], [280, 155], [80, 155], [80, 245], [280, 245], [280, 310]],
    dtype=np.int32,
)
base_left = np.array([[500 - x, y] for x, y in base_right], dtype=np.int32)
base_straight = np.array(
    [[250, 60], [360, 200], [295, 200], [295, 360], [205, 360], [205, 200], [140, 200]],
    dtype=np.int32,
)

for name, poly in [("RIGHT", base_right), ("LEFT", base_left), ("STRAIGHT", base_straight)]:
    canvas_filled = np.full((420, 500, 3), 255, dtype=np.uint8)
    cv2.fillPoly(canvas_filled, [poly], (0, 0, 0))
    cv2.imwrite(f"test_markers/arrow_{name}_filled.png", canvas_filled)

    canvas_outline = np.full((420, 500, 3), 255, dtype=np.uint8)
    cv2.polylines(canvas_outline, [poly], True, (0, 0, 200), 6)
    cv2.imwrite(f"test_markers/arrow_{name}_outlined_red.png", canvas_outline)

print("Generated test AprilTags and arrows in ./test_markers/")