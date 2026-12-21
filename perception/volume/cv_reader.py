"""Single-frame, calibration-free local CV volume reader for a 50 mL graduated cylinder.

Pipeline:
1. Detect all 46 graduation curves (50 down to 5 mL) directly via detect_ticks().
2. Locate the cylinder tube's left/right walls around the ticks to obtain true center,
   width, perspective taper, and roll angle, then fit a smooth quadratic 3D projective
   tick-curvature profile b_tick(y) across the wide 5/10 mL graduation arcs.
3. Self-calibrate the liquid color in CIELAB from the solid-liquid band below 5 mL,
   trace the high-contrast bottom-up Air->Liquid boundary across the full cylinder
   width (using orthogonal-hue rejection against wrong-color background bottles), and
   anchor the liquid level using both the outer side-wall rim junctions (|u| ~ 0.90-0.95,
   unaffected by the narrower inner rear dome) and the 1-DOF upper-arc projective fit.
4. When viewing an ellipse from above, refine the front-arc position by integrating the
   color-universal local-body transition (3D CIELAB distance to the local solid liquid
   body + dye-chroma gain) along the exact tick-parallel front curve across all clean
   columns, then interpolate between adjacent 1 mL ticks (keeping 4-5 and 50-51 mL
   endpoint margins).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .detect_ticks import detect_ticks
from .result import Reading


@dataclass
class _CylinderModel:
    """Cylinder wall lines, roll slope, and 3D projective tick-curvature model."""

    y_mid: float
    pitch: float
    x_left_0: float
    m_left: float
    x_right_0: float
    m_right: float
    c0: float  # Front-arc sag b_tick at y_mid (pixels; >0 bows downward)
    c1: float  # Linear term in normalized height yr = (y - y_mid) / (45 * pitch)
    c2: float  # Quadratic term in yr (captures perspective non-linearity & lens curvature)
    y_side_ticks: dict[int, float]  # Side-wall height y_side for each tick 5..50 mL
    curves: dict[int, np.ndarray]

    def x_left(self, y):
        return self.x_left_0 + self.m_left * (y - self.y_mid)

    def x_right(self, y):
        return self.x_right_0 + self.m_right * (y - self.y_mid)

    def x_center(self, y):
        return 0.5 * (self.x_left(y) + self.x_right(y))

    def radius(self, y):
        return np.maximum(1.0, 0.5 * (self.x_right(y) - self.x_left(y)))

    @property
    def roll_slope(self) -> float:
        """Cylinder axis dx/dy; a horizontal circle tilts by dy/dx = -roll_slope."""
        return 0.5 * (self.m_left + self.m_right)

    def b_tick(self, y):
        """Front-wall ellipse semi-axis (pixels) at image row y."""
        yr = (np.asarray(y, dtype=np.float64) - self.y_mid) / max(1.0, 45.0 * self.pitch)
        val = self.c0 + self.c1 * yr + self.c2 * (yr * yr)
        return float(val) if np.ndim(y) == 0 else val

    def b_rear_approx(self, y):
        """Approximate rear-arc semi-axis (pixels) for coarse projective upper-arc fit."""
        db_dy = max(0.0, self.c1 / max(1.0, 45.0 * self.pitch))
        denom = max(0.5, 1.0 + 2.0 * db_dy)
        return 0.92 * self.b_tick(y) / denom

    def y_side_of_volume(self, volume):
        """Map volume (scalar or array, including 1 mL beyond 5 and 50) to y_side."""
        mls = np.arange(5, 51, dtype=np.float64)
        ys = np.array([self.y_side_ticks[int(ml)] for ml in mls], dtype=np.float64)
        vol = np.asarray(volume, dtype=np.float64)
        out = np.interp(vol, mls, ys)
        low_pitch = ys[0] - ys[1]  # y(5) - y(6) > 0
        high_pitch = ys[-2] - ys[-1]  # y(49) - y(50) > 0
        out = np.where(vol < 5.0, ys[0] + (5.0 - vol) * low_pitch, out)
        out = np.where(vol > 50.0, ys[-1] - (vol - 50.0) * high_pitch, out)
        return float(out) if np.ndim(volume) == 0 else out

    def volume_of_y_side(self, y_side: float) -> float:
        """Inverse map from a side-wall height y_side to approximate volume (mL)."""
        mls = np.arange(5, 51, dtype=np.float64)
        ys = np.array([self.y_side_ticks[int(ml)] for ml in mls], dtype=np.float64)
        # ys decreases as ml increases; reverse for np.interp.
        ys_inc = ys[::-1]
        mls_dec = mls[::-1]
        if y_side < ys_inc[0]:
            high_pitch = ys[-2] - ys[-1]
            return 50.0 + (ys_inc[0] - y_side) / max(1e-6, high_pitch)
        if y_side > ys_inc[-1]:
            low_pitch = ys[0] - ys[1]
            return 5.0 - (y_side - ys_inc[-1]) / max(1e-6, low_pitch)
        return float(np.interp(y_side, ys_inc, mls_dec))

    def front_arc_y(self, u: np.ndarray, volume: float) -> np.ndarray:
        """Predicted front-arc rows for normalized cylinder coordinates u in [-1, 1]."""
        ys = self.y_side_of_volume(volume)
        a = float(self.radius(ys))
        b = float(self.b_tick(ys))
        shape = np.sqrt(np.maximum(0.0, 1.0 - u * u))
        return ys - self.roll_slope * (a * u) + b * shape

    def rear_arc_y(self, u: np.ndarray, volume: float) -> np.ndarray:
        """Predicted rear-arc rows for normalized cylinder coordinates u in [-1, 1]."""
        ys = self.y_side_of_volume(volume)
        a = float(self.radius(ys))
        b = float(self.b_rear_approx(ys))
        shape = np.sqrt(np.maximum(0.0, 1.0 - u * u))
        return ys - self.roll_slope * (a * u) - b * shape

    def upper_arc_y(self, u: np.ndarray, volume: float) -> np.ndarray:
        """Predicted top (Air->Liquid) boundary of the liquid surface at volume."""
        ys = self.y_side_of_volume(volume)
        if float(self.b_tick(ys)) >= 0.0:
            return self.rear_arc_y(u, volume)
        return self.front_arc_y(u, volume)

    def tick_row_at_center(self, ml: int) -> float:
        """Evaluate tick ml at the true cylinder center x_c (uses observed curve if covered)."""
        curve = self.curves[ml]
        y_side = self.y_side_ticks[ml]
        xc = float(self.x_center(y_side))
        if curve[0, 0] <= xc <= curve[-1, 0]:
            return float(np.interp(xc, curve[:, 0], curve[:, 1]))
        return float(y_side + self.b_tick(y_side))


def _fit_wall_line(
    edge_map: np.ndarray,
    y_top: int,
    y_mid: float,
    x_min: int,
    x_max: int,
    base_slope: float,
    slope_delta: float = 0.045,
) -> tuple[float, float, float]:
    """Find the strongest continuous vertical cylinder edge x(y) = x0 + m*(y - y_mid)."""
    height, width = edge_map.shape
    x_min = max(1, int(x_min))
    x_max = min(width - 2, int(x_max))
    if x_max <= x_min or height < 10:
        return float(0.5 * (x_min + x_max)), base_slope, 0.0

    n_rows = min(height, 160)
    row_idx = np.linspace(0, height - 1, n_rows).astype(int)
    dy = (y_top + row_idx).astype(np.float32) - np.float32(y_mid)
    sampled = edge_map[row_idx]

    slopes = np.linspace(base_slope - slope_delta, base_slope + slope_delta, 19)
    xs0 = np.arange(x_min, x_max + 1, dtype=np.float32)
    best_score = -1.0
    best_x0 = float(0.5 * (x_min + x_max))
    best_slope = base_slope

    for slope in slopes:
        cols = np.rint(xs0[None, :] + np.float32(slope) * dy[:, None]).astype(np.int32)
        valid = (cols >= 0) & (cols < width)
        vals = np.where(valid, sampled[np.arange(n_rows)[:, None], np.clip(cols, 0, width - 1)], 0.0)
        q40 = np.percentile(vals, 40, axis=0)
        med = np.median(vals, axis=0)
        scores = 0.6 * q40 + 0.4 * med
        idx = int(np.argmax(scores))
        if float(scores[idx]) > best_score:
            best_score = float(scores[idx])
            best_x0 = float(xs0[idx])
            best_slope = float(slope)
    return best_x0, best_slope, best_score


def _fit_cylinder_model(image: np.ndarray, curves_list: list[np.ndarray]) -> _CylinderModel | None:
    """Estimate cylinder walls and quadratic 3D projective tick curvature from the 46 curves."""
    curves = {50 - i: curve.astype(np.float64) for i, curve in enumerate(curves_list)}
    h, w = image.shape[:2]

    tick_mids = np.array(
        [[0.5 * (c[0, 0] + c[-1, 0]), 0.5 * (c[0, 1] + c[-1, 1])] for c in curves.values()],
        dtype=np.float64,
    )
    y_50 = float(np.median(curves[50][:, 1]))
    y_5 = float(np.median(curves[5][:, 1]))
    y_mid = 0.5 * (y_50 + y_5)
    pitch = (y_5 - y_50) / 45.0
    if pitch < 3.0:
        return None
    axis_slope = float(np.polyfit(tick_mids[:, 1] - y_mid, tick_mids[:, 0], 1)[0])
    axis_slope = float(np.clip(axis_slope, -0.15, 0.15))

    long_mls = [ml for ml in range(5, 51, 5)]
    left_at_mid = [
        float(curves[ml][0, 0] - axis_slope * (curves[ml][0, 1] - y_mid)) for ml in long_mls
    ]
    right_at_mid = [
        float(curves[ml][-1, 0] - axis_slope * (curves[ml][-1, 1] - y_mid)) for ml in long_mls
    ]
    tick_left = float(np.percentile(left_at_mid, 15))
    tick_right = float(np.percentile(right_at_mid, 85))

    y_top = max(0, int(round(y_50 - 2.0 * pitch)))
    y_bot = min(h, int(round(y_5 + 2.0 * pitch)))
    x_band_lo = max(0, int(round(tick_left - 10.0 * pitch)))
    x_band_hi = min(w, int(round(max(tick_left + 22.0 * pitch, tick_right + 12.0 * pitch))))
    band = image[y_top:y_bot, x_band_lo:x_band_hi]
    smooth = cv2.GaussianBlur(band.astype(np.float32), (0, 0), max(0.8, pitch * 0.05))
    gx = np.abs(cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)).max(axis=2)
    dil_r = max(1, int(round(pitch * 0.06)))
    edge_map = cv2.dilate(gx, np.ones((1, 2 * dil_r + 1), np.uint8))

    left_min = max(1, int(round(tick_left - 4.0 * pitch)) - x_band_lo)
    left_max = min(edge_map.shape[1] - 2, int(round(tick_left + 0.6 * pitch)) - x_band_lo)
    x_l0_local, m_l, s_l = _fit_wall_line(edge_map, y_top, y_mid, left_min, left_max, axis_slope)
    x_l0 = x_l0_local + x_band_lo

    right_min = max(
        int(round(tick_right + 0.4 * pitch)) - x_band_lo,
        int(round(x_l0 + 7.5 * pitch)) - x_band_lo,
    )
    right_max = min(edge_map.shape[1] - 2, int(round(x_l0 + 16.0 * pitch)) - x_band_lo)
    if right_max <= right_min:
        return None
    x_r0_local, m_r, s_r = _fit_wall_line(edge_map, y_top, y_mid, right_min, right_max, axis_slope)
    x_r0 = x_r0_local + x_band_lo

    diameter = x_r0 - x_l0
    if not (7.0 * pitch <= diameter <= 16.5 * pitch) or min(s_l, s_r) < 3.0:
        return None

    roll = 0.5 * (m_l + m_r)
    scale_h = max(1.0, 45.0 * pitch)

    # Fit b_tick(y) = c0 + c1*yr + c2*yr^2 across the graduation curves, strongly weighting
    # the wide 5-mL and 10-mL marks so short-tick endpoint smoothing does not flatten b_tick.
    design_rows = []
    targets = []
    base_weights = []
    for ml, curve in curves.items():
        xs, ys = curve[:, 0], curve[:, 1]
        xc = 0.5 * ((x_l0 + m_l * (ys - y_mid)) + (x_r0 + m_r * (ys - y_mid)))
        rad = np.maximum(1.0, 0.5 * ((x_r0 + m_r * (ys - y_mid)) - (x_l0 + m_l * (ys - y_mid))))
        u = (xs - xc) / rad
        inside = np.abs(u) <= 0.94
        if np.count_nonzero(inside) < 5:
            continue
        xs, ys, xc, u = xs[inside], ys[inside], xc[inside], u[inside]
        s = np.sqrt(1.0 - u * u)
        span_s = float(np.ptp(s))
        if ml % 5 != 0 and span_s < 0.06:
            continue
        if span_s < 0.03:
            continue
        y_unrolled = ys + roll * (xs - xc)
        ds = s - np.mean(s)
        dy_u = y_unrolled - np.mean(y_unrolled)
        yr = float((np.mean(ys) - y_mid) / scale_h)
        design_rows.append(np.column_stack((ds, yr * ds, (yr * yr) * ds)))
        targets.append(dy_u)
        w_tick = 4.0 if ml % 10 == 0 else (2.0 if ml % 5 == 0 else 0.25)
        base_weights.append(np.full(len(ds), w_tick, dtype=np.float64))

    if not design_rows:
        return None

    A = np.vstack(design_rows)
    b_vec = np.concatenate(targets)
    w_init = np.concatenate(base_weights)
    w_vec = w_init.copy()

    params = np.zeros(3, dtype=np.float64)
    delta = max(1.0, 0.08 * pitch)
    reg = np.diag([1e-5, 1e-5, 1e-3])
    for _ in range(4):
        sw = np.sqrt(w_vec)
        Aw = A * sw[:, None]
        bw = b_vec * sw
        params = np.linalg.solve(Aw.T @ Aw + reg, Aw.T @ bw)
        resid = np.abs(A @ params - b_vec)
        huber = np.where(resid <= delta, 1.0, delta / np.maximum(resid, 1e-6))
        w_vec = w_init * huber

    c0, c1, c2 = float(params[0]), float(params[1]), float(params[2])

    y_side_ticks: dict[int, float] = {}
    for ml, curve in curves.items():
        xs, ys = curve[:, 0], curve[:, 1]
        xc = 0.5 * ((x_l0 + m_l * (ys - y_mid)) + (x_r0 + m_r * (ys - y_mid)))
        rad = np.maximum(1.0, 0.5 * ((x_r0 + m_r * (ys - y_mid)) - (x_l0 + m_l * (ys - y_mid))))
        u = np.clip((xs - xc) / rad, -0.98, 0.98)
        s = np.sqrt(np.maximum(0.0, 1.0 - u * u))
        y_unrolled = ys + roll * (xs - xc)
        yr = float((np.mean(ys) - y_mid) / scale_h)
        b_k = c0 + c1 * yr + c2 * (yr * yr)
        y_side_ticks[ml] = float(np.median(y_unrolled - b_k * s))

    return _CylinderModel(
        y_mid=y_mid,
        pitch=pitch,
        x_left_0=x_l0,
        m_left=m_l,
        x_right_0=x_r0,
        m_right=m_r,
        c0=c0,
        c1=c1,
        c2=c2,
        y_side_ticks=y_side_ticks,
        curves=curves,
    )


def _build_ink_mask(shape: tuple[int, int], curves: dict[int, np.ndarray], pitch: float) -> np.ndarray:
    """Boolean mask covering all 46 detected tick curves so ink doesn't pollute liquid edges."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    thickness = max(3, int(round(pitch * 0.32)))
    for curve in curves.values():
        pts = np.rint(curve).astype(np.int32)
        cv2.polylines(mask, [pts], False, 255, thickness)
    return mask > 0


def _build_digit_mask_horiz(L: np.ndarray, u_grid: np.ndarray) -> np.ndarray:
    """Detect narrow dark printed digits via 1D horizontal median (preserves horizontal menisci)."""
    win = 11
    pad = win // 2
    padded = np.pad(L, ((0, 0), (pad, pad)), mode="edge")
    horiz_med = np.median(np.lib.stride_tricks.sliding_window_view(padded, win, axis=1), axis=-1)
    mask = ((horiz_med - L) > 18.0) & (np.abs(u_grid)[None, :] <= 0.88)
    if mask.any():
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return mask


def _sample_cylinder_grid(
    image: np.ndarray,
    ink_mask: np.ndarray,
    model: _CylinderModel,
    u_grid: np.ndarray,
    y_top: int,
    y_bot: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp the cylinder interior into a regular (row, u) grid in CIELAB and ink mask."""
    ys = np.arange(y_top, y_bot, dtype=np.float32)
    xc = model.x_center(ys).astype(np.float32)
    rad = model.radius(ys).astype(np.float32)
    map_x = xc[:, None] + rad[:, None] * u_grid[None, :].astype(np.float32)
    map_y = np.broadcast_to(ys[:, None], map_x.shape).astype(np.float32)

    bgr_grid = cv2.remap(
        image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    lab_grid = cv2.cvtColor(bgr_grid, cv2.COLOR_BGR2LAB).astype(np.float32)
    ink_grid = cv2.remap(
        ink_mask.astype(np.uint8) * 255,
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ) > 0
    return lab_grid, ink_grid, ys


def _inpaint_ink_vertically(grid: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Replace thin horizontal ink bands along each column by linear interpolation."""
    out = grid.copy()
    n_rows, n_cols = out.shape
    rows = np.arange(n_rows)
    for col in range(n_cols):
        bad = mask[:, col]
        if not bad.any():
            continue
        good = ~bad
        if np.count_nonzero(good) >= 2:
            out[bad, col] = np.interp(rows[bad], rows[good], out[good, col])
    return out


def _detect_liquid_level(image: np.ndarray, model: _CylinderModel):
    """Find the liquid front-arc reading point using 3D geometry + body-color refinement."""
    h, w = image.shape[:2]
    pitch = model.pitch
    y_side_50 = model.y_side_ticks[50]
    y_side_5 = model.y_side_ticks[5]
    max_b = max(abs(float(model.b_tick(y_side_5))), abs(float(model.b_tick(y_side_50))), pitch)

    y_top = max(0, int(np.floor(y_side_50 - max_b - 3.5 * pitch)))
    y_bot = min(h, int(np.ceil(y_side_5 + max_b + 4.5 * pitch)))
    if y_bot - y_top < 20:
        return None, {}

    n_cols = 81
    u_grid = np.linspace(-0.95, 0.95, n_cols)
    ink_mask = _build_ink_mask((h, w), model.curves, pitch)
    lab_grid, ink_grid, ys = _sample_cylinder_grid(image, ink_mask, model, u_grid, y_top, y_bot)

    L = lab_grid[:, :, 0]
    a_ch = lab_grid[:, :, 1] - 128.0
    b_ch = lab_grid[:, :, 2] - 128.0

    # --- Step 3A: Self-calibrate liquid chroma from the solid band below 5 mL ---
    y_5_front = float(model.front_arc_y(np.array([0.0]), 5.0)[0])
    inner_cols = np.abs(u_grid) <= 0.65

    def _band_color(lo_p: float, hi_p: float):
        r0 = max(0, int(round(y_5_front + lo_p * pitch)) - y_top)
        r1 = min(len(ys), int(round(y_5_front + hi_p * pitch)) - y_top)
        if r1 <= r0:
            return None
        sel = ~ink_grid[r0:r1, :][:, inner_cols]
        a_vals = a_ch[r0:r1, :][:, inner_cols][sel]
        b_vals = b_ch[r0:r1, :][:, inner_cols][sel]
        L_vals = L[r0:r1, :][:, inner_cols][sel]
        if a_vals.size < 20:
            return None
        ma, mb, mL = float(np.median(a_vals)), float(np.median(b_vals)), float(np.median(L_vals))
        return ma, mb, mL, float(np.hypot(ma, mb))

    sample = _band_color(1.6, 3.4)
    if sample is None or sample[3] < 9.0:
        sample = _band_color(2.4, 4.2)
    if sample is None or sample[3] < 9.0:
        return None, {"status_hint": "meniscus_not_visible"}

    liq_a, liq_b, liq_L, chroma_liq = sample
    da, db = liq_a / chroma_liq, liq_b / chroma_liq

    # Signed projection onto THIS photo's liquid chroma axis, penalizing orthogonal
    # hue deviations so wrong-color background bottles behind the cylinder are rejected.
    # Clip at 0 before smoothing so a strongly negative wrong-color bottle directly
    # behind the air region acts identically to neutral air and doesn't pull the edge down.
    dye_along = a_ch * da + b_ch * db
    dye_perp = np.abs(-a_ch * db + b_ch * da)
    dye_raw = np.maximum(dye_along - 0.8 * dye_perp, 0.0)

    k_v = max(3, int(round(pitch * 0.22)) | 1)
    digit_mask_3b = _build_digit_mask_horiz(L, u_grid)
    dye_smooth = cv2.GaussianBlur(_inpaint_ink_vertically(dye_raw, ink_grid | digit_mask_3b), (3, k_v), 0)
    L_smooth = cv2.GaussianBlur(_inpaint_ink_vertically(L, ink_grid), (3, k_v), 0)
    a_smooth = cv2.GaussianBlur(_inpaint_ink_vertically(a_ch, ink_grid), (3, k_v), 0)
    b_smooth = cv2.GaussianBlur(_inpaint_ink_vertically(b_ch, ink_grid), (3, k_v), 0)

    # --- Step 3B: Bottom-up Air->Liquid upper boundary y_top(u) ---
    dye_thresh = max(7.0, 0.22 * chroma_liq)
    scan_thresh = dye_thresh
    if db < -0.65:
        # Cool lighting gives empty glass a nonzero blue tint; measure it above 50 mL
        # and interpolate 22% above that baseline so warm/neutral scenes stay at 0.22.
        r_50_hi = int(round(y_side_50 - 0.5 * pitch)) - y_top
        if r_50_hi > 0:
            top_band = dye_smooth[:r_50_hi, inner_cols]
            if top_band.size:
                air_dye = float(np.percentile(top_band, 25))
                if 0.0 < air_dye < 0.22 * chroma_liq:
                    scan_thresh = max(7.0, air_dye + 0.22 * (chroma_liq - air_dye))
    start_row = min(len(ys) - 1, max(0, int(round(y_5_front + 2.4 * pitch)) - y_top))
    sustain = max(3, int(round(0.95 * pitch)))
    grad_w = max(2, int(round(0.28 * pitch)))

    y_top_obs = np.full(n_cols, np.nan, dtype=np.float64)
    for col in range(n_cols):
        profile = dye_smooth[:, col]
        seed_lo = max(0, start_row - max(2, int(round(0.6 * pitch))))
        seed_hi = min(len(ys), start_row + max(2, int(round(0.8 * pitch))))
        if np.median(profile[seed_lo:seed_hi]) < scan_thresh:
            continue

        air_run = 0
        boundary_idx = 0
        found_air = False
        for r in range(start_row, -1, -1):
            if profile[r] < scan_thresh:
                air_run += 1
                if air_run >= sustain:
                    boundary_idx = r + sustain
                    found_air = True
                    break
            else:
                air_run = 0
        if not found_air:
            y_top_obs[col] = float(y_top)
            continue

        win = max(3, int(round(0.85 * pitch)))
        lo = max(grad_w, boundary_idx - win)
        hi = min(len(ys) - grad_w - 1, boundary_idx + win)
        if hi <= lo:
            y_top_obs[col] = float(y_top + boundary_idx)
            continue
        idxs = np.arange(lo, hi + 1)
        step_grad = profile[idxs + grad_w] - profile[idxs - grad_w]
        step_grad = np.where(profile[idxs + grad_w] >= 0.8 * scan_thresh, step_grad, -1e9)
        best_r = int(idxs[int(np.argmax(step_grad))])
        y_top_obs[col] = float(y_top + best_r)

    valid_top = np.isfinite(y_top_obs)
    if np.count_nonzero(valid_top) < n_cols // 3:
        return None, {"status_hint": "meniscus_not_visible"}

    # --- Step 3C: Coarse volume anchor (outer wall rim + 1-DOF upper-arc fit) ---
    # 1) Full-width projective fit to upper boundary (works at all viewing angles).
    v_grid = np.linspace(2.5, 53.5, 511)
    u_v = u_grid[valid_top]
    y_v = y_top_obs[valid_top]
    huber_d = max(2.0, 0.35 * pitch)
    losses = np.empty(len(v_grid), dtype=np.float64)
    for i, v in enumerate(v_grid):
        pred = model.upper_arc_y(u_v, float(v))
        err = np.abs(y_v - pred)
        losses[i] = float(np.mean(np.minimum(err, 2.0 * huber_d)))
    v_proj = float(v_grid[int(np.argmin(losses))])

    # 2) Outer wall rim (|u| in [0.89, 0.95]): due to cylindrical refraction, liquid
    # fills out to R_out while the air-viewed rear dome stays inside R_in (~0.85*R_out).
    # Thus the outer rim directly observes y_side(V) without rear-dome height bias.
    rim_mask = valid_top & (np.abs(u_grid) >= 0.89)
    v_anchor = v_proj
    if np.count_nonzero(rim_mask) >= 4:
        rim_y = y_top_obs[rim_mask]
        rim_u = u_grid[rim_mask]
        rim_yside = rim_y + model.roll_slope * model.radius(rim_y) * rim_u
        v_rim = float(np.median([model.volume_of_y_side(float(y_s)) for y_s in rim_yside]))
        # Use v_rim when looking down at an ellipse (where rear-dome bias occurs) and
        # v_rim stays consistent with v_proj.
        ys_check = model.y_side_of_volume(v_proj)
        if float(model.b_tick(ys_check)) >= 0.25 * pitch and abs(v_rim - v_proj) <= 3.5:
            v_anchor = v_rim

    if v_anchor < 3.4 or v_anchor > 51.8:
        y_fc = float(model.front_arc_y(np.array([0.0]), v_anchor)[0])
        front_pt = (int(round(float(model.x_center(y_fc)))), y_fc)
        return front_pt, _pack_diag(model, u_grid, y_top_obs, v_anchor, v_anchor, used_front_refine=False)

    # --- Step 3D: Universal Local-Body-Color Front-Arc Refinement ---
    ys_a = model.y_side_of_volume(v_anchor)
    b_front_a = float(model.b_tick(ys_a))
    v_final = v_anchor
    used_front_refine = False

    if b_front_a >= 0.30 * pitch:
        # Sample the LOCAL solid liquid body color 1.2..3.5 pitches below the anchored
        # front arc so lighting gradients along the cylinder height cancel out.
        y_f_anchor = ys_a + b_front_a
        br0 = max(0, int(round(y_f_anchor + 1.2 * pitch)) - y_top)
        br1 = min(len(ys), int(round(y_f_anchor + 3.5 * pitch)) - y_top)
        body_L, body_a, body_b = liq_L, liq_a, liq_b
        if br1 > br0 + 3:
            sel_b = ~ink_grid[br0:br1, :][:, inner_cols]
            if np.count_nonzero(sel_b) >= 20:
                body_L = float(np.median(L[br0:br1, :][:, inner_cols][sel_b]))
                body_a = float(np.median(a_ch[br0:br1, :][:, inner_cols][sel_b]))
                body_b = float(np.median(b_ch[br0:br1, :][:, inner_cols][sel_b]))

        # Universal 3D CIELAB distance to solid liquid body:
        # works regardless of whether the elliptical top is brighter (Blue/Red) or
        # darker/grayer (Green/Yellow) than the liquid body below!
        d_body = np.sqrt(
            0.6 * (L_smooth - body_L) ** 2
            + (a_smooth - body_a) ** 2
            + (b_smooth - body_b) ** 2
        )

        front_cols = np.abs(u_grid) <= 0.85
        u_f = u_grid[front_cols]
        col_idxs = np.flatnonzero(front_cols)

        # Mask out dark printed digits (10, 20, 30, 40, 50) and tick strokes at the
        # probe rows (a0, b1, b2) -- NOT at the arc row f0 itself, so a meniscus sitting
        # directly on an integer tick (5, 10, 15, 20, 25 mL) keeps full center support!
        L_horiz_med = cv2.medianBlur(L.astype(np.uint8), 5).astype(np.float32)
        digit_mask = (L_horiz_med - L) > 18.0
        bad_mask = ink_grid | digit_mask

        gap = max(2, min(int(round(0.38 * pitch)), int(round(0.45 * b_front_a))))
        far_gap = max(gap + 1, min(int(round(0.90 * pitch)), int(round(2.2 * gap))))

        v_lo = max(3.5, v_anchor - 2.2)
        v_hi = min(51.5, v_anchor + 1.4)
        v_cand = np.linspace(v_lo, v_hi, int(round((v_hi - v_lo) / 0.05)) + 1)
        scores = np.full(len(v_cand), -1e9, dtype=np.float64)

        n_rows_grid = len(ys)
        for i, v in enumerate(v_cand):
            f_rows = np.rint(model.front_arc_y(u_f, float(v))).astype(np.int32) - y_top
            above_r = f_rows - gap
            below1_r = f_rows + gap
            below2_r = f_rows + far_gap

            in_bounds = (above_r >= 0) & (below2_r < n_rows_grid)
            if np.count_nonzero(in_bounds) < 12:
                continue
            ci = col_idxs[in_bounds]
            ar = above_r[in_bounds]
            b1 = below1_r[in_bounds]
            b2 = below2_r[in_bounds]

            clean = (~bad_mask[ar, ci]) & (~bad_mask[b1, ci]) & (~bad_mask[b2, ci])
            if np.count_nonzero(clean) < 10:
                continue
            ci, ar, b1, b2 = ci[clean], ar[clean], b1[clean], b2[clean]

            # Above probe must lie inside the dyed elliptical top (rejects the rear arc!).
            in_top = dye_smooth[ar, ci] >= 0.65 * dye_thresh
            step_body = d_body[ar, ci] - np.maximum(d_body[b1, ci], d_body[b2, ci])
            step_dye = np.minimum(dye_smooth[b1, ci], dye_smooth[b2, ci]) - dye_smooth[ar, ci]
            col_score = np.where(
                in_top, np.maximum(step_body, 0.0) + 0.5 * np.maximum(step_dye, 0.0), 0.0
            )
            col_score.sort()
            trim = max(1, len(col_score) // 7)
            trimmed = col_score[trim:-trim] if len(col_score) > 2 * trim else col_score
            # Mild prior keeps refinement anchored near the rim/projective estimate.
            prior = 1.0 / (1.0 + ((float(v) - v_anchor) / 2.2) ** 2)
            scores[i] = float(np.mean(trimmed)) * prior

        best_idx = int(np.argmax(scores))
        peak_score = float(scores[best_idx])
        valid_scores = scores[scores > -1e8]
        baseline = float(np.median(valid_scores)) if valid_scores.size else 0.0
        if peak_score >= 4.0 and peak_score >= baseline + 1.0:
            v_final = float(v_cand[best_idx])
            used_front_refine = True

    y_front_center = float(model.front_arc_y(np.array([0.0]), v_final)[0])
    x_read = int(round(float(model.x_center(y_front_center))))
    return (x_read, y_front_center), _pack_diag(model, u_grid, y_top_obs, v_anchor, v_final, used_front_refine)


def _pack_diag(
    model: _CylinderModel,
    u_grid: np.ndarray,
    y_top_obs: np.ndarray,
    v0: float,
    v_final: float,
    used_front_refine: bool,
) -> dict:
    def _curve_xy(ys_curve):
        xs = model.x_center(ys_curve) + model.radius(ys_curve) * u_grid
        return np.column_stack((xs, ys_curve))

    valid = np.isfinite(y_top_obs)
    obs_xs = model.x_center(y_top_obs[valid]) + model.radius(y_top_obs[valid]) * u_grid[valid]
    return {
        "model": model,
        "v0": v0,
        "v_final": v_final,
        "used_front_refine": used_front_refine,
        "upper_obs": np.column_stack((obs_xs, y_top_obs[valid])),
        "rear_arc": _curve_xy(model.rear_arc_y(u_grid, v_final)),
        "front_arc": _curve_xy(model.front_arc_y(u_grid, v_final)),
    }


def _interpolate_ticks(y: float, anchors: dict[int, float]) -> tuple[Reading, dict[int, float]]:
    """Interpolate volume from adjacent 1 mL ticks, keeping 4-5 mL and 50-51 mL margins."""
    ticks = sorted(anchors.items(), reverse=True)
    if len(ticks) < 2:
        return Reading("cv", "unreadable", reason="no_scale_marks"), {}
    if any(a[1] >= b[1] for a, b in zip(ticks, ticks[1:])):
        return Reading("cv", "unreadable", reason="inconsistent_scale_marks"), {}

    for (ml, row), (inner_ml, inner_row), outside, status in (
        (ticks[0], ticks[1], ticks[0][0] == 50 and y < ticks[0][1], "above_range"),
        (ticks[-1], ticks[-2], ticks[-1][0] == 5 and y > ticks[-1][1], "below_range"),
    ):
        if outside:
            excess = abs((y - row) * (inner_ml - ml) / (inner_row - row))
            if excess > 1.0 + 1e-9:
                return Reading("cv", status), {ml: row, inner_ml: inner_row}
            volume = ml + min(excess, 1.0) * (1 if ml == 50 else -1)
            return Reading("cv", "ok", float(volume)), {ml: row, inner_ml: inner_row}

    for ml, row in (ticks[0], ticks[-1]):
        if abs(y - row) <= 0.5:
            pair = dict(ticks[:2]) if ml == 50 else dict(ticks[-2:])
            return Reading("cv", "ok", float(ml)), pair

    for (upper_ml, top_y), (lower_ml, bot_y) in zip(ticks, ticks[1:]):
        if top_y <= y <= bot_y:
            frac = (y - top_y) / (bot_y - top_y)
            return Reading("cv", "ok", float(upper_ml + frac * (lower_ml - upper_ml))), {
                upper_ml: top_y,
                lower_ml: bot_y,
            }
    return Reading("cv", "unreadable", reason="missing_bracketing_marks"), {}


def read_cv(image: np.ndarray) -> tuple[Reading, dict]:
    """Read liquid volume from a single BGR image without any calibration."""
    detection = detect_ticks(image)
    if detection.status != "ok":
        return Reading("cv", "unreadable", reason=detection.reason or "no_scale_found"), {
            "strategy": "cv_ticks",
            "tick_detection_failure": detection.reason,
        }

    model = _fit_cylinder_model(image, detection.curves)
    if model is None:
        return Reading("cv", "unreadable", reason="cylinder_walls_not_found"), {
            "strategy": "cv_ticks",
            "tick_curves": {50 - i: c for i, c in enumerate(detection.curves)},
        }

    point, liq_diag = _detect_liquid_level(image, model)
    diagnostics = {
        "strategy": "cv_geometry",
        "tick_curves": model.curves,
        "model": model,
        **liq_diag,
    }
    if point is None:
        return Reading("cv", "unreadable", reason="meniscus_not_visible"), diagnostics

    px, py = point
    y_side_final = model.y_side_of_volume(liq_diag["v_final"])
    reading, pair = _interpolate_ticks(y_side_final, model.y_side_ticks)
    diagnostics["reading_point"] = point
    diagnostics["meniscus_y"] = py
    diagnostics["interpolation_marks"] = pair
    diagnostics["anchors_at_center"] = {ml: model.tick_row_at_center(ml) for ml in range(5, 51)}
    return reading, diagnostics


def draw_debug(image: np.ndarray, reading: Reading, diagnostics: dict) -> np.ndarray:
    """Draw detected ticks, cylinder walls, fitted rear/front arcs, and reading point."""
    canvas = image.copy()
    scale = max(0.55, min(1.8, image.shape[0] / 1800))
    thick = max(1, int(round(scale * 2)))

    used = diagnostics.get("interpolation_marks", {})
    for ml, curve in diagnostics.get("tick_curves", {}).items():
        color = (255, 255, 0) if ml in used else (190, 190, 120)
        cv2.polylines(canvas, [np.rint(curve).astype(np.int32)], False, color, thick if ml in used else 1)

    model: _CylinderModel | None = diagnostics.get("model")
    if model is not None:
        y0 = max(0, int(round(model.y_side_ticks[50] - 2 * model.pitch)))
        y1 = min(image.shape[0] - 1, int(round(model.y_side_ticks[5] + 3 * model.pitch)))
        for fn in (model.x_left, model.x_right):
            p0 = (int(round(float(fn(y0)))), y0)
            p1 = (int(round(float(fn(y1)))), y1)
            cv2.line(canvas, p0, p1, (0, 180, 255), thick, cv2.LINE_AA)

    if "upper_obs" in diagnostics and len(diagnostics["upper_obs"]) >= 2:
        pts = np.rint(diagnostics["upper_obs"]).astype(np.int32)
        cv2.polylines(canvas, [pts], False, (255, 140, 0), thick, cv2.LINE_AA)
    if "rear_arc" in diagnostics:
        pts = np.rint(diagnostics["rear_arc"]).astype(np.int32)
        cv2.polylines(canvas, [pts], False, (0, 230, 120), thick, cv2.LINE_AA)
    if "front_arc" in diagnostics:
        pts = np.rint(diagnostics["front_arc"]).astype(np.int32)
        cv2.polylines(canvas, [pts], False, (210, 50, 230), thick + 1, cv2.LINE_AA)

    if diagnostics.get("reading_point") is not None:
        px, py = diagnostics["reading_point"]
        cv2.circle(canvas, (int(round(px)), int(round(py))), max(4, int(round(5 * scale))), (0, 0, 255), -1)

    label = reading.reason or reading.status
    if reading.volume_ml is not None:
        label = f"{reading.reported_volume_ml:.1f} mL"
    mode = "front-refined" if diagnostics.get("used_front_refine") else "projective"
    lines = [
        f"cv: {label}",
        f"Mode: {mode}" if "v0" in diagnostics else f"Scale: {diagnostics.get('strategy', 'cv')}",
    ]
    if "v0" in diagnostics:
        lines.append(f"Anchor V0: {diagnostics['v0']:.2f} mL")
    for idx, text in enumerate(lines):
        y_pos = int(round((28 + idx * 32) * scale))
        cv2.putText(canvas, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(canvas, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), thick, cv2.LINE_AA)
    return canvas
