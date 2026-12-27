"""Register one time-paired Quanta head depth image to RGB, using the physical camera calibration.

The capture directory contains rgb.png, depth.png, pair.json and SDK readback.json.
Pass the two corresponding ROS CameraInfo messages (YAML or JSON) and the actual
image kind for each stream. Output samples remain sparse; invalid depth is zero.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def tf_matrix(edge):
    t = edge["transform"]
    q = [t["rotation"].get(k, 0.0) for k in "xyzw"]
    if not np.isclose(np.linalg.norm(q), 1, atol=0.002):
        raise ValueError("Invalid TF quaternion")
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(q).as_matrix()
    matrix[:3, 3] = [t.get("translation", {}).get(k, 0.0) for k in "xyz"]
    if not np.isfinite(matrix).all():
        raise ValueError("Invalid TF translation")
    return matrix


def optical_transform(edges, depth_frame, color_frame):
    # Use the driver's intradevice TF. The robot description separately publishes
    # nominal mount transforms, including another parent of the color frame.
    tf = {(e["header"]["frameId"], e["childFrameId"]): e for e in edges}
    depth = depth_frame.removesuffix("_optical_frame") + "_frame"
    color = color_frame.removesuffix("_optical_frame") + "_frame"
    depth_from_color = tf_matrix(tf[depth, color])
    depth_from_optical = tf_matrix(tf[depth, depth_frame])
    color_from_optical = tf_matrix(tf[color, color_frame])
    return np.linalg.inv(color_from_optical) @ np.linalg.inv(depth_from_color) @ depth_from_optical


class Camera:
    def __init__(self, info, frame, shape, kind):
        header = info["header"]
        if header.get("frame_id", header.get("frameId")) != frame:
            raise ValueError("CameraInfo and image have different optical frames")
        self.rectified = kind == "rectified"
        width, height = int(info["width"]), int(info["height"])
        roi = info.get("roi") or {}
        left, top = int(roi.get("x_offset", 0)), int(roi.get("y_offset", 0))
        rw, rh = int(roi.get("width") or width), int(roi.get("height") or height)
        bx, by = int(info.get("binning_x") or 1), int(info.get("binning_y") or 1)
        if (min(width, height, rw, rh, bx, by) <= 0 or min(left, top) < 0
                or rw + left > width or rh + top > height or (rw // bx, rh // by) != shape[::-1]):
            raise ValueError("CameraInfo resolution/ROI/binning does not match SDK pixels")
        k_raw = np.asarray(info["k"], float).reshape(3, 3)
        if k_raw[0, 0] <= 0 or not np.isfinite(k_raw).all():
            raise ValueError("Uncalibrated CameraInfo")
        self.rotation = np.eye(3)
        self.model = info.get("distortion_model", "")
        self.d = np.asarray(info.get("d", []), float)
        if self.rectified:
            projection = np.asarray(info["p"], float).reshape(3, 4)
            if not np.allclose(projection[:, 3], 0):
                raise ValueError("Expected monocular projection in each camera's optical frame")
            self.k = projection[:, :3].copy()
            self.rotation = np.asarray(info["r"], float).reshape(3, 3)
            if not (np.allclose(self.rotation @ self.rotation.T, np.eye(3), atol=1e-5)
                    and np.isclose(np.linalg.det(self.rotation), 1, atol=1e-5)):
                raise ValueError("Invalid rectification rotation")
        else:
            if self.model not in ("plumb_bob", "rational_polynomial", "equidistant") and np.any(self.d):
                raise ValueError(f"Unsupported raw distortion model {self.model}")
            self.k = k_raw.copy()
        self.k[0, 2] -= left
        self.k[1, 2] -= top
        self.k[0] /= bx
        self.k[1] /= by
        if (min(self.k[0, 0], self.k[1, 1]) <= 0 or not np.isfinite(self.k).all()
                or not np.isfinite(self.d).all() or not np.allclose(self.k[2], [0, 0, 1])):
            raise ValueError("Invalid pinhole calibration")

    def rays(self, uv):
        uv = np.asarray(uv, float).reshape(-1, 1, 2)
        if self.rectified:
            xy = cv2.undistortPoints(uv, self.k, None)
        elif self.model == "equidistant":
            xy = cv2.fisheye.undistortPoints(uv, self.k, self.d)
        else:
            xy = cv2.undistortPoints(uv, self.k, self.d if self.d.size else None)
        return np.column_stack((xy.reshape(-1, 2), np.ones(len(uv)))) @ self.rotation

    def project(self, xyz):
        points = np.ascontiguousarray(xyz @ self.rotation.T).reshape(-1, 1, 3)
        zero = np.zeros(3)
        if not self.rectified and self.model == "equidistant":
            uv, _ = cv2.fisheye.projectPoints(points, zero, zero, self.k, self.d)
        else:
            dist = self.d if self.d.size and not self.rectified else None
            uv, _ = cv2.projectPoints(points, zero, zero, self.k, dist)
        return uv.reshape(-1, 2), points[:, 0, 2]


def register_depth(depth_mm, depth_camera, color_camera, color_from_depth, image_shape):
    if depth_mm.ndim != 2 or depth_mm.dtype != np.uint16:
        raise ValueError("Expected single-channel 16UC1 depth in millimetres")
    ys, xs = np.nonzero(depth_mm)
    if not len(xs):
        raise ValueError("No valid depth measurements")
    xyz = depth_camera.rays(np.column_stack((xs, ys))) * (depth_mm[ys, xs, None] / 1000)
    color_xyz = xyz @ color_from_depth[:3, :3].T + color_from_depth[:3, 3]
    uv, z = color_camera.project(color_xyz)
    h, w = image_shape
    ok = np.isfinite(uv).all(axis=1) & (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1)
    ok &= (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
    if not np.any(ok):
        raise ValueError("No depth samples project into RGB")
    pixels = np.rint(uv[ok]).astype(int)
    buffer = np.full((h, w), np.inf)
    np.minimum.at(buffer, (pixels[:, 1], pixels[:, 0]), z[ok])
    buffer[~np.isfinite(buffer)] = 0
    if buffer.max() * 1000 > np.iinfo(np.uint16).max:
        raise ValueError("Registered depth outside millimetre image range")
    return np.rint(buffer * 1000).astype(np.uint16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    for name in ("depth", "rgb"):
        parser.add_argument(f"--{name}-info", required=True, type=Path)
        parser.add_argument(f"--{name}-kind", required=True, choices=["raw", "rectified"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    pair = json.loads((args.capture / "pair.json").read_text())
    if abs(pair["depth"]["stamp_ns"] - pair["rgb"]["stamp_ns"]) > 10_000_000:
        parser.error("Capture time mismatch exceeds 10 ms")
    data = json.loads((args.capture / "readback.json").read_text())
    depth = cv2.imread(str(args.capture / "depth.png"), cv2.IMREAD_UNCHANGED)
    rgb = cv2.imread(str(args.capture / "rgb.png"))
    if depth is None or rgb is None or list(depth.shape) != pair["depth"]["shape"] or list(rgb.shape) != pair["rgb"]["shape"]:
        parser.error("Image files do not match capture metadata")
    depth_frame, rgb_frame = pair["depth"]["frame"], pair["rgb"]["frame"]
    depth_model = Camera(yaml.safe_load(args.depth_info.read_text()), depth_frame, depth.shape, args.depth_kind)
    rgb_model = Camera(yaml.safe_load(args.rgb_info.read_text()), rgb_frame, rgb.shape[:2], args.rgb_kind)
    transform = optical_transform(data["tf_static"], depth_frame, rgb_frame)
    out = register_depth(depth, depth_model, rgb_model, transform, rgb.shape[:2])
    if args.output.suffix.lower() != ".png" or not cv2.imwrite(str(args.output), out):
        parser.error("Could not save registered depth as a lossless 16-bit PNG")
    print(f"{np.count_nonzero(out)} RGB pixels have a measured depth")


if __name__ == "__main__":
    main()
