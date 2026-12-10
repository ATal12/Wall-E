#!/usr/bin/env python3
"""
Calibrate the Arducam IMX291 120-degree USB camera (strong barrel distortion).
Print a checkerboard (default 9x6 inner corners, 25 mm squares), keep it flat,
and run:   python3 calibrate_rgb.py --cam 0 --out imx291_calib.npz
SPACE = capture a view when corners are detected (aim for 20+ views: tilt it, move it
to the corners and edges of the frame), Q = finish. Then:
   python3 depth_fusion.py --calib imx291_calib.npz --trt --auto-roi
Use the same --width/--height here as in depth_fusion.py (or at least the same aspect).
"""
import argparse

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--cam", type=int, default=0)
p.add_argument("--width", type=int, default=1280)
p.add_argument("--height", type=int, default=720)
p.add_argument("--cols", type=int, default=9, help="inner corners per row")
p.add_argument("--rows", type=int, default=6, help="inner corners per column")
p.add_argument("--square-mm", type=float, default=25.0)
p.add_argument("--out", default="imx291_calib.npz")
a = p.parse_args()

cap = cv2.VideoCapture(a.cam, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)

pattern = (a.cols, a.rows)
objp = np.zeros((a.cols * a.rows, 3), np.float32)
objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square_mm
obj_pts, img_pts, size = [], [], None
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)

while True:
    ok, frame = cap.read()
    if not ok:
        continue
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    size = gray.shape[::-1]
    found, corners = cv2.findChessboardCorners(
        gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    vis = frame.copy()
    if found:
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
        cv2.drawChessboardCorners(vis, pattern, corners, found)
    cv2.putText(vis, f"views: {len(obj_pts)}  SPACE=capture  Q=done", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("calibrate", vis)
    k = cv2.waitKey(1) & 0xFF
    if k == ord(" ") and found:
        obj_pts.append(objp)
        img_pts.append(corners)
    elif k in (ord("q"), 27):
        break

cap.release()
cv2.destroyAllWindows()
if len(obj_pts) < 10:
    raise SystemExit("Need at least 10 views (20+ recommended)")

# rational model handles the strong barrel distortion of a 120-degree lens better
rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None,
                                         flags=cv2.CALIB_RATIONAL_MODEL)
print(f"RMS reprojection error: {rms:.3f} px (good: < 0.5)\nK=\n{K}\ndist={dist.ravel()}")
np.savez(a.out, K=K, dist=dist, size=np.array(size))
print("saved", a.out)
