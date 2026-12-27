"""Onboard RGB-D observations for the EX001 simulation. Depth is axial distance in meters."""
from collections import Counter

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter


CAMERAS = ("camera_front", "camera_left", "camera_right")


class SensorNoise:
    # Temporal noise estimated from the static December 3 RGB-D capture; see sim/README.md.
    depth_distance_m = (.45, .75, 1.05, 1.40, 1.90, 2.60)
    depth_sigma_mm = (.8, 2.2, 3.7, 5.9, 12.4, 12.6)

    def __init__(self, scale=1., seed=0):
        if not np.isfinite(scale) or scale < 0 or seed < 0:
            raise ValueError("Sensor noise scale must be finite and nonnegative; seed must be nonnegative")
        self.scale, self.seed = float(scale), int(seed)
        self.counts = Counter()

    @staticmethod
    def add_arguments(parser):
        parser.add_argument("--sensor-noise-scale", type=float, default=1.,
                            help="Scale camera noise and dropout (0 for ideal MuJoCo images)")
        parser.add_argument("--sensor-seed", type=int, default=0,
                            help="Camera noise seed, independent of episode and policy RNGs")

    @classmethod
    def from_args(cls, args):
        return cls(getattr(args, "sensor_noise_scale", 1.), getattr(args, "sensor_seed", 0))

    def settings(self):
        return {"profile": "ex001-static-v1", "scale": self.scale, "seed": self.seed}

    def rng(self, camera, depth, frame, preview):
        stream = (CAMERAS.index(camera), int(depth), int(preview))
        automatic = frame is None
        if automatic:
            frame = self.counts[stream]
            self.counts[stream] += 1
        return np.random.default_rng([self.seed, *stream, int(automatic), frame])

    def rgb(self, pixels, camera, rng):
        sigma, rho = (1.6, .35) if camera == CAMERAS[0] else (1., .55)
        # Correlated channel variation plus independent per-channel read noise.
        shared = rng.standard_normal((*pixels.shape[:2], 1), dtype=np.float32)
        individual = rng.standard_normal(pixels.shape, dtype=np.float32)
        delta = np.sqrt(rho) * shared + np.sqrt(1. - rho) * individual
        return np.clip(np.rint(pixels + self.scale * sigma * delta), 0, 255).astype(np.uint8)

    def depth(self, meters, far, rng):
        valid = np.isfinite(meters) & (meters > 0) & (meters < far * (1. - 1e-5))
        z = np.where(valid, meters, 0.)
        # Mark both sides of a jump or hole, without wrapping at the image border.
        spread = maximum_filter(z, size=3, mode="nearest") - minimum_filter(z, size=3, mode="nearest")
        edge = spread > np.maximum(.03, .03 * z)
        dropout = np.minimum(1., self.scale * np.where(edge, .037, .001))
        sigma = np.interp(z, self.depth_distance_m, self.depth_sigma_mm)
        noise = rng.standard_normal(z.shape, dtype=np.float32)
        measured_mm = np.rint(z * 1000. + self.scale * sigma * noise)
        keep = valid & (rng.random(z.shape, dtype=np.float32) >= dropout) & (measured_mm > 0)
        return np.where(keep, measured_mm * .001, np.nan).astype(meters.dtype)


def image_from(sim, camera, depth=False, option=None, *, frame=None, preview=False):
    """Capture one exposure. An explicit frame id reproduces it for other consumers."""
    renderer = sim.renderer
    if depth:
        renderer.enable_depth_rendering()
    try:
        renderer.update_scene(sim.data, camera=camera, scene_option=option)
        pixels = renderer.render().copy()
    finally:
        if depth:
            renderer.disable_depth_rendering()
    # Free viewer cameras and robot-only FK depth renders are not physical measurements.
    if option is not None or not isinstance(camera, str) or camera not in CAMERAS or not sim.sensor_noise.scale:
        return pixels
    noise = sim.sensor_noise
    rng = noise.rng(camera, depth, frame, preview)
    if depth:
        return noise.depth(pixels, sim.model.stat.extent * sim.model.vis.map.zfar, rng)
    return noise.rgb(pixels, camera, rng)


def depth_mm(depth):
    valid = np.isfinite(depth) & (depth > 0) & (depth < 65.535)
    return np.where(valid, np.rint(depth * 1000), 0).astype(np.uint16)


def depth_gray(depth, near, span):
    valid = np.isfinite(depth) & (depth > 0)
    gray = 255 * (1 - np.clip((depth - near) / span, 0, 1))
    return np.where(valid, gray, 0).astype(np.uint8)
