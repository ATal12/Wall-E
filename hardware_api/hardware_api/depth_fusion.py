#!/usr/bin/env python3
"""
Depth Anything V2 (relative depth from IMX291 RGB) + Arducam ToF (metric depth,
centered in the RGB field of view) -> metric, dense depth map on Jetson Orin Nano.

Pipeline
  1. Grab RGB frame (IMX291) and ToF depth frame (240x180, ~0.2-4 m).
  2. Run Depth Anything V2 -> relative *inverse* depth (disparity-like, bigger = closer).
  3. Map the ToF frame into the centered ROI of the RGB image.
  4. Robustly fit  pred = s * (1/d_tof) + t  over the ROI (Huber IRLS).
  5. Convert the whole prediction to metric depth: d = 1 / ((pred - t) / s).
  6. "Plug in" the real ToF values wherever the ToF is valid and confident.

Usage
  python3 depth_fusion.py                       # live, USB camera 0, ToF on CSI 0
  python3 depth_fusion.py --image test.jpg      # one still image + one ToF frame
  python3 depth_fusion.py --headless --save out # no GUI, write PNG/NPY files
  python3 depth_fusion.py --no-tof              # Depth Anything only (relative)

Hardware: Arducam IMX291 120-deg (diagonal) USB camera + Arducam ToF (240x180, 70-deg diagonal)
  python3 calibrate_rgb.py                      # once: checkerboard calibration -> imx291_calib.npz
  python3 depth_fusion.py --calib imx291_calib.npz --auto-roi   # undistort + locate the ToF ROI
  (the printed '--roi x0 y0 x1 y1' can be reused on later runs, skipping the search)

TensorRT (optional, ~1.5-3x faster model step)
  python3 depth_fusion.py --build-engine        # export ONNX + build FP16 engine (once, on the Jetson)
  python3 depth_fusion.py --trt                 # run with da_v2_<model>_fp16.engine
  python3 depth_fusion.py --trt --engine my.engine
If the engine file is missing or TensorRT can't load it, it falls back to PyTorch.
"""
import argparse
import math
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

MODELS = {
    "small": "depth-anything/Depth-Anything-V2-Small-hf",
    "base": "depth-anything/Depth-Anything-V2-Base-hf",
    "large": "depth-anything/Depth-Anything-V2-Large-hf",
}


# --------------------------------------------------------------------------- #
# Depth Anything V2
# --------------------------------------------------------------------------- #
def net_input_hw(input_size=518):
    """Fixed network input (H, W): both multiples of 14 (DINOv2 patch size), ~16:9."""
    h = input_size // 14 * 14
    w = int(h * 16 / 9) // 14 * 14
    return h, w


class DepthAnything:
    """PyTorch (fp16 on CUDA) backend."""

    def __init__(self, size="small", input_size=518):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        model_id = MODELS[size]
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        # force a fixed (multiple of 14) input so latency is predictable
        h, w = net_input_hw(input_size)
        self.proc.size = {"height": h, "width": w}
        self.proc.keep_aspect_ratio = False
        self.model = (
            AutoModelForDepthEstimation.from_pretrained(model_id)
            .to(self.device, dtype=self.dtype)
            .eval()
        )

    @torch.inference_mode()
    def __call__(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pv = self.proc(images=rgb, return_tensors="pt")["pixel_values"]
        pv = pv.to(self.device, dtype=self.dtype)
        out = self.model(pixel_values=pv).predicted_depth  # (1, h, w) relative inverse depth
        out = F.interpolate(out.unsqueeze(1), size=bgr.shape[:2],
                            mode="bicubic", align_corners=False)[0, 0]
        return out.float().cpu().numpy()


# --------------------------------------------------------------------------- #
# TensorRT backend
# --------------------------------------------------------------------------- #
def build_engine(size="small", input_size=518, engine_path=None):
    """Export ONNX (fixed shape) and build an FP16 TensorRT engine. Run on the Jetson."""
    from transformers import AutoModelForDepthEstimation

    h, w = net_input_hw(input_size)
    engine_path = engine_path or default_engine_path(size, input_size)
    onnx_path = os.path.splitext(engine_path)[0] + ".onnx"

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(pixel_values=x).predicted_depth

    print(f"[trt] exporting ONNX ({h}x{w}) -> {onnx_path}")
    model = AutoModelForDepthEstimation.from_pretrained(MODELS[size]).eval()
    torch.onnx.export(Wrap(model), torch.randn(1, 3, h, w), onnx_path,
                      input_names=["input"], output_names=["depth"], opset_version=17)

    trtexec = "/usr/src/tensorrt/bin/trtexec"
    if not os.path.exists(trtexec):
        trtexec = "trtexec"
    cmd = [trtexec, f"--onnx={onnx_path}", f"--saveEngine={engine_path}", "--fp16"]
    print("[trt] building engine (takes a few minutes):", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"[trt] done -> {engine_path}")
    return engine_path


def default_engine_path(size="small", input_size=518):
    h, w = net_input_hw(input_size)
    return f"da_v2_{size}_{h}x{w}_fp16.engine"


class DepthAnythingTRT:
    """TensorRT backend: preprocessing and upsampling stay on the GPU."""

    def __init__(self, engine_path, input_size=518):
        import tensorrt as trt

        self.h, self.w = net_input_hw(input_size)
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("Engine failed to deserialize (built on a different "
                               "TensorRT version/device? rebuild with --build-engine)")
        self.ctx = self.engine.create_execution_context()
        dev = "cuda"
        self.inp = torch.empty((1, 3, self.h, self.w), dtype=torch.float32, device=dev)
        self.out = torch.empty((1, self.h, self.w), dtype=torch.float32, device=dev)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        self.ctx.set_tensor_address("input", self.inp.data_ptr())
        self.ctx.set_tensor_address("depth", self.out.data_ptr())
        self.stream = torch.cuda.current_stream()

    @torch.inference_mode()
    def __call__(self, bgr):
        x = torch.from_numpy(np.ascontiguousarray(bgr)).cuda(non_blocking=True)
        x = x[..., [2, 1, 0]].permute(2, 0, 1).unsqueeze(0).float() / 255.0  # BGR->RGB, NCHW
        x = F.interpolate(x, size=(self.h, self.w), mode="bilinear", align_corners=False)
        self.inp.copy_((x - self.mean) / self.std)
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        d = F.interpolate(self.out.unsqueeze(1), size=bgr.shape[:2],
                          mode="bicubic", align_corners=False)[0, 0]
        return d.cpu().numpy()


def make_depth_model(args):
    if args.trt:
        engine = args.engine or default_engine_path(args.model, args.input_size)
        try:
            if not os.path.exists(engine):
                raise FileNotFoundError(f"{engine} not found (run with --build-engine)")
            m = DepthAnythingTRT(engine, args.input_size)
            print(f"[depth] TensorRT engine: {engine}")
            return m
        except Exception as e:
            print(f"[depth] TensorRT unavailable ({e}); falling back to PyTorch")
    print("[depth] PyTorch backend")
    return DepthAnything(args.model, args.input_size)


# --------------------------------------------------------------------------- #
# Arducam ToF
# --------------------------------------------------------------------------- #
class ArducamToF:
    def __init__(self, csi_index=0, max_range_m=4, conf_thresh=30):
        import ArducamDepthCamera as ac  # pip install ArducamDepthCamera

        self.ac = ac
        self.conf_thresh = conf_thresh
        self.cam = ac.ArducamCamera()
        if self.cam.open(ac.Connection.CSI, csi_index) != 0:
            raise RuntimeError("Could not open ToF camera (check CSI index / driver)")
        if self.cam.start(ac.FrameType.DEPTH) != 0:
            raise RuntimeError("Could not start ToF depth stream")
        try:
            self.cam.setControl(ac.Control.RANGE, max_range_m)
        except Exception as e:  # SDK versions differ (m vs mm)
            print("[tof] could not set RANGE:", e)

    def read(self, timeout_ms=2000):
        """Returns (depth_m float32 HxW with NaN = invalid, or None)."""
        frame = self.cam.requestFrame(timeout_ms)
        if frame is None or not isinstance(frame, self.ac.DepthData):
            return None
        depth = np.array(frame.depth_data, dtype=np.float32).copy()
        conf = np.array(frame.confidence_data, dtype=np.float32).copy()
        self.cam.releaseFrame(frame)

        valid_vals = depth[np.isfinite(depth) & (depth > 0)]
        if valid_vals.size and np.median(valid_vals) > 20:  # SDK returned millimetres
            depth /= 1000.0
        depth[(conf < self.conf_thresh) | ~np.isfinite(depth) | (depth <= 0)] = np.nan
        return depth

    def close(self):
        self.cam.stop()
        self.cam.close()


# --------------------------------------------------------------------------- #
# Geometry: where does the ToF field of view land in the RGB image?
# --------------------------------------------------------------------------- #
def tof_fov_from_diagonal(diag_deg=70.0, aspect=(4, 3)):
    """Arducam ToF (240x180, 4:3) is specified as 70 deg *diagonal*.
    Returns (horizontal, vertical) FOV in degrees assuming a rectilinear lens."""
    k = math.tan(math.radians(diag_deg / 2)) / math.hypot(*aspect)
    return (math.degrees(2 * math.atan(k * aspect[0])),
            math.degrees(2 * math.atan(k * aspect[1])))


def compute_roi(w, h, f_px, tof_fov, cx=None, cy=None):
    """ROI (x0, y0, x1, y1) in RGB pixels covered by the ToF FOV, from the RGB
    camera's focal length in pixels (pinhole model, parallax ignored).
    The ROI may extend past the frame edge; tof_to_rgb_frame handles that."""
    cx = w / 2 if cx is None else cx
    cy = h / 2 if cy is None else cy
    hw = f_px * math.tan(math.radians(tof_fov[0] / 2))
    hh = f_px * math.tan(math.radians(tof_fov[1] / 2))
    return int(cx - hw), int(cy - hh), int(cx + hw), int(cy + hh)


def tof_to_rgb_frame(tof, shape, roi):
    """Paste ToF depth (resized, nearest) into a full-size NaN canvas."""
    h, w = shape
    x0, y0, x1, y1 = roi
    canvas = np.full((h, w), np.nan, np.float32)
    rw, rh = x1 - x0, y1 - y0
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if rw < 4 or rh < 4 or cx1 <= cx0 or cy1 <= cy0:
        return canvas
    resized = cv2.resize(tof, (rw, rh), interpolation=cv2.INTER_NEAREST)
    canvas[cy0:cy1, cx0:cx1] = resized[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    return canvas


def auto_roi(pred, tof, init_roi, shape, max_d=3.8, ds=4):
    """Refine the ToF ROI by maximizing the correlation between Depth Anything's
    inverse depth and the ToF inverse depth. Searches ROI scale and x/y shift
    around `init_roi` (4:3 aspect kept). Needs a scene with real depth variation
    (not a flat wall). Returns (roi, score) with score = Pearson r in [-1, 1]."""
    h, w = shape
    th, tw = tof.shape
    valid = np.isfinite(tof) & (tof > 0.2) & (tof < max_d)
    if valid.sum() < 2000:
        return init_roi, -1.0
    inv = 1.0 / tof[valid]
    inv = inv - inv.mean()
    inv_n = np.linalg.norm(inv) + 1e-9

    ps = cv2.resize(pred, (w // ds, h // ds), interpolation=cv2.INTER_AREA)
    sh, sw = ps.shape
    x0, y0, x1, y1 = init_roi
    cx, cy = (x0 + x1) / 2 / ds, (y0 + y1) / 2 / ds
    rw, rh = (x1 - x0) / ds, (y1 - y0) / ds

    best, best_roi = -2.0, init_roi
    for k in np.linspace(0.6, 1.3, 15):
        for dy in range(-12, 13):
            for dx in range(-12, 13):
                a0, b0 = int(round(cx + dx - k * rw / 2)), int(round(cy + dy - k * rh / 2))
                a1, b1 = int(round(cx + dx + k * rw / 2)), int(round(cy + dy + k * rh / 2))
                if a0 < 0 or b0 < 0 or a1 > sw or b1 > sh or a1 - a0 < 16 or b1 - b0 < 12:
                    continue
                crop = cv2.resize(ps[b0:b1, a0:a1], (tw, th), interpolation=cv2.INTER_AREA)
                v = crop[valid] - crop[valid].mean()
                r = float(v @ inv) / ((np.linalg.norm(v) + 1e-9) * inv_n)
                if r > best:
                    best, best_roi = r, (a0 * ds, b0 * ds, a1 * ds, b1 * ds)
    return best_roi, best


# --------------------------------------------------------------------------- #
# Fitting + fusion
# --------------------------------------------------------------------------- #
def fit_affine_inverse(pred, tof_full, min_d=0.2, max_d=4.0, iters=6):
    """Fit pred = s * (1/d) + t with Huber-style IRLS. Returns (s, t) or None."""
    m = np.isfinite(tof_full) & (tof_full > min_d) & (tof_full < max_d)
    if m.sum() < 200:
        return None
    x = 1.0 / tof_full[m]
    y = pred[m].astype(np.float64)
    A = np.stack([x, np.ones_like(x)], 1)
    w = np.ones_like(x)
    sol = np.array([1.0, 0.0])
    for _ in range(iters):
        sw = np.sqrt(w)
        sol, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
        r = y - A @ sol
        mad = np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-6
        w = 1.0 / np.maximum(1.0, np.abs(r) / (1.5 * mad))
    s, t = sol
    if s <= 1e-6:  # inverse depth must increase with closeness
        return None
    return float(s), float(t)


def to_metric(pred, s, t, min_d=0.1, max_d=20.0):
    inv = (pred - t) / s
    inv = np.clip(inv, 1.0 / max_d, 1.0 / min_d)
    return (1.0 / inv).astype(np.float32)


def plug_in_tof(depth, tof_full, feather=0):
    """Overwrite with real ToF values where valid. feather>0 blends the border."""
    valid = np.isfinite(tof_full)
    out = depth.copy()
    if feather > 0:
        a = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), feather)
        a = np.where(valid, a, 0.0)
        out = np.where(valid, a * np.nan_to_num(tof_full) + (1 - a) * depth, depth)
    else:
        out[valid] = tof_full[valid]
    return out.astype(np.float32)


# --------------------------------------------------------------------------- #
# Camera + visualisation helpers
# --------------------------------------------------------------------------- #
def open_rgb(args):
    if args.csi_rgb:  # IMX291 on a MIPI/CSI port
        pipe = (
            f"nvarguscamerasrc sensor-id={args.cam} ! "
            f"video/x-raw(memory:NVMM),width={args.width},height={args.height},framerate=30/1 ! "
            "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! "
            "appsink drop=1"
        )
        cap = cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
    else:  # USB / UVC version
        cap = cv2.VideoCapture(args.cam, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise RuntimeError("Could not open RGB camera")
    return cap


def colorize(d, lo, hi):
    n = np.clip((d - lo) / (hi - lo), 0, 1)
    return cv2.applyColorMap((255 * (1 - n)).astype(np.uint8), cv2.COLORMAP_TURBO)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", help="use a still image instead of the live RGB camera")
    p.add_argument("--cam", type=int, default=0, help="RGB camera index / sensor-id")
    p.add_argument("--csi-rgb", action="store_true", help="IMX291 is on CSI (nvargus) not USB")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--model", choices=MODELS, default="small")
    p.add_argument("--input-size", type=int, default=518,
                   help="network input height (multiple of 14); smaller = faster, softer. "
                        "Engines are built for one size, so rebuild if you change it")
    p.add_argument("--trt", action="store_true", help="use a TensorRT engine (falls back to PyTorch)")
    p.add_argument("--engine", help="path to a .engine file (default: da_v2_<model>_<HxW>_fp16.engine)")
    p.add_argument("--build-engine", action="store_true",
                   help="export ONNX + build the FP16 engine, then exit")
    p.add_argument("--tof-csi", type=int, default=0)
    p.add_argument("--no-tof", action="store_true")
    p.add_argument("--rgb-f-px", type=float, default=1150.0,
                   help="RGB focal length in pixels at 1920 px width (scaled to the actual "
                        "width). The 120 deg (diagonal) IMX291 lens is strongly barrel-distorted, "
                        "so this is only a starting estimate: use --auto-roi or --calib")
    p.add_argument("--calib", help="npz from calibrate_rgb.py; RGB frames are undistorted and "
                                   "the true focal length is used for the ROI")
    p.add_argument("--tof-fov", type=float, nargs=2, default=[62.8, 37.9],
                   metavar=("H", "V"), help="ToF FOV in degrees; default is Arducam's B0410 "
                                            "spec for Jetson (62.8 H x 37.9 V = 70 diagonal)")
    p.add_argument("--tof-range", type=int, choices=(2, 4), default=4,
                   help="ToF mode: 2 = near mode (2 m), 4 = far mode (4 m)")
    p.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   help="fixed ToF ROI in RGB pixels (e.g. printed by --auto-roi)")
    p.add_argument("--auto-roi", action="store_true",
                   help="refine the ROI from the first good frame by correlating ToF with "
                        "Depth Anything (point at a scene with depth variation, not a wall)")
    p.add_argument("--feather", type=float, default=3.0, help="blend sigma at ToF border (px)")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--save", default="", help="output prefix for PNG/NPY files")
    args = p.parse_args()

    if args.build_engine:
        build_engine(args.model, args.input_size, args.engine)
        sys.exit(0)

    da = make_depth_model(args)
    # warm-up so the first live frame isn't slow (CUDA/TensorRT init)
    da(np.zeros((args.height, args.width, 3), np.uint8))
    tof = None if args.no_tof else ArducamToF(args.tof_csi, args.tof_range)
    cap = None if args.image else open_rgb(args)
    max_d = args.tof_range - 0.2  # ignore the noisy far edge of the ToF range

    calib = np.load(args.calib) if args.calib else None
    undist = None  # (map1, map2, newK), built on the first frame
    roi_cur = tuple(args.roi) if args.roi else None
    auto_pending = args.auto_roi and roi_cur is None

    s_t = None  # smoothed (s, t)
    n, t0 = 0, time.time()
    try:
        while True:
            if args.image:
                bgr = cv2.imread(args.image)
                if bgr is None:
                    raise RuntimeError(f"Cannot read {args.image}")
            else:
                ok, bgr = cap.read()
                if not ok:
                    continue
            h, w = bgr.shape[:2]

            if calib is not None:
                if undist is None:
                    cw, ch = [int(v) for v in calib["size"]]
                    K = calib["K"].copy()
                    K[0] *= w / cw
                    K[1] *= h / ch
                    newK, _ = cv2.getOptimalNewCameraMatrix(K, calib["dist"], (w, h), 0)
                    m1, m2 = cv2.initUndistortRectifyMap(K, calib["dist"], None, newK,
                                                         (w, h), cv2.CV_16SC2)
                    undist = (m1, m2, newK)
                bgr = cv2.remap(bgr, undist[0], undist[1], cv2.INTER_LINEAR)

            pred = da(bgr)  # relative inverse depth, same size as bgr
            fused, roi = None, None

            if tof is not None:
                tof_depth = tof.read()
                if tof_depth is not None:
                    if undist is not None:
                        f_px, cx, cy = undist[2][0, 0], undist[2][0, 2], undist[2][1, 2]
                    else:
                        f_px, cx, cy = args.rgb_f_px * w / 1920.0, None, None
                    if roi_cur is None:
                        roi_cur = compute_roi(w, h, f_px, args.tof_fov, cx, cy)
                        print(f"[roi] initial estimate: --roi {' '.join(map(str, roi_cur))}")
                    if auto_pending:
                        best, score = auto_roi(pred, tof_depth, roi_cur, (h, w), max_d)
                        if score > 0.5:
                            roi_cur, auto_pending = best, False
                            print(f"[roi] auto-ROI r={score:.2f}  ->  --roi {' '.join(map(str, roi_cur))}")
                        else:
                            print(f"[roi] auto-ROI r={score:.2f} too low; need a scene with depth "
                                  "variation at 0.5-3 m. Retrying on the next frame")
                    roi = roi_cur
                    tof_full = tof_to_rgb_frame(tof_depth, (h, w), roi)
                    fit = fit_affine_inverse(pred, tof_full, max_d=max_d)
                    if fit is not None:
                        # EMA keeps the scale stable between frames
                        s_t = np.array(fit) if s_t is None else 0.8 * s_t + 0.2 * np.array(fit)
                    if s_t is not None:
                        metric = to_metric(pred, *s_t)
                        fused = plug_in_tof(metric, tof_full, args.feather)

            n += 1
            fps = n / (time.time() - t0)

            rel_vis = cv2.applyColorMap(
                cv2.normalize(pred, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
                cv2.COLORMAP_INFERNO)
            panels = [bgr, rel_vis]
            if fused is not None:
                fv = colorize(fused, 0.2, 5.0)
                if roi:
                    cv2.rectangle(fv, roi[:2], roi[2:], (255, 255, 255), 2)
                    cv2.rectangle(panels[0], roi[:2], roi[2:], (0, 255, 0), 2)
                cv2.putText(fv, f"center: {fused[h // 2, w // 2]:.2f} m  {fps:.1f} FPS",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                panels.append(fv)
            view = np.hstack([cv2.resize(x, (w // 2, h // 2)) for x in panels])

            if args.save:
                os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
                cv2.imwrite(args.save + "_view.png", view)
                np.save(args.save + "_relative.npy", pred)
                if fused is not None:
                    np.save(args.save + "_metric_m.npy", fused)
                    cv2.imwrite(args.save + "_metric_vis.png", colorize(fused, 0.2, 5.0))

            if not args.headless:
                cv2.imshow("RGB | Depth Anything (relative) | fused metric", view)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            elif args.image:
                break
            if args.image and args.headless is False and args.save == "":
                cv2.waitKey(0)
                break
    finally:
        if cap:
            cap.release()
        if tof:
            tof.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()