#!/usr/bin/env python3
"""
Generates mathematically valid QR code PNGs (STOP, LEFT, RIGHT, STRAIGHT)
using OpenCV's built-in QRCodeEncoder and verifies each with QRCodeDetector.
"""

import os
import cv2

os.makedirs("test_markers", exist_ok=True)

params = cv2.QRCodeEncoder.Params()
params.correction_level = cv2.QRCODE_ENCODER_CORRECT_LEVEL_M
encoder = cv2.QRCodeEncoder.create(params)
verifier = cv2.QRCodeDetector()

commands = ["STOP", "LEFT", "RIGHT", "STRAIGHT"]

for cmd in commands:
    raw_qr = encoder.encode(cmd)  # 1 pixel per module
    scaled = cv2.resize(raw_qr, None, fx=15, fy=15, interpolation=cv2.INTER_NEAREST)
    # Add 4-module-equivalent white quiet zone (60 px)
    qr_img = cv2.copyMakeBorder(scaled, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)

    out_path = os.path.join("test_markers", f"qr_{cmd}.png")
    cv2.imwrite(out_path, qr_img)

    # Round-trip verification using the exact same detector as vision_system.py
    decoded, _, _ = verifier.detectAndDecode(qr_img)
    status = "OK" if decoded == cmd else f"MISMATCH (got '{decoded}')"
    print(f"Saved {out_path} -> Round-trip decode: {status}")