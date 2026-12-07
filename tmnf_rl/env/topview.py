"""Floor of a map from a top-view screenshot, for maps whose block list does not describe it.

Level 3 is the case in point: its platform is a strip about half a block wide built from
overlapping pieces, so walls.py's block model (whole 32 m cells) cannot place its edges.

Pixels are told apart by colour. Grass is green (g well above r and b); the track (platform,
road, start and finish blocks) is not. The light pixels (bright, grey) are the platform itself
and serve for the registration: world (x, z) maps to pixel (u, v) by

    (u, v) = offset + scale * R(angle) @ F @ (x, z)

with F one of the 8 axis orientations (the game's top view and the editor's differ). The fit
maximizes how deep the center line and any other driven lines lie inside the light pixels
(a looking-down camera makes the map a similarity: one scale), tried on the few largest light
regions (the stands are light too); the track is the region the lines lie deep in and also cover
(lines shrunk into a small light block would lie deep in it too). The floor is then every non-grass
pixel connected to the driven lines, plus small enclosed holes (lights on the start block).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .centerline import Centerline
from .geometry import xz
from .walls import WallMap

GRASS_G_OVER_B = 15  # grass: g - b and g - r at least these (0-255 scale); the dark band at the
# platform's edge (about (96, 111, 94)) counts as grass, the half-grey edge pixel as floor
GRASS_G_OVER_R = 10
LIGHT_MIN = 130  # light (platform) pixels: every channel at least this, channels within LIGHT_CHROMA
LIGHT_CHROMA = 40
BORDER_FRACTION = 0.02  # light regions this close to the image's edges are not the track
MAX_HOLE_M2 = 100.0  # enclosed non-floor areas up to this size become floor
CLOSE_GAPS_M = 3.0  # grass-coloured slits up to this wide inside the track (seams between pieces) are floor
SCORE_CAP_M = 3.0  # a line point deeper than this inside the light pixels scores no more...
CENTERING_WEIGHT = 0.05  # ...but for this share of its depth
COVER_M = 20.0  # the track's light pixels all lie within this of a driven line (blocks at the ends included)
MAX_SCALE_CHANGE = 1.3  # the fitted scale stays within this factor of the bounding-box estimate

# F: world (x, z) -> the image axes before rotation; all 8 signed permutations.
ORIENTATIONS = tuple(
    np.array(m, dtype=float)
    for m in ([[1, 0], [0, 1]], [[-1, 0], [0, 1]], [[1, 0], [0, -1]], [[-1, 0], [0, -1]],
              [[0, 1], [1, 0]], [[0, -1], [1, 0]], [[0, 1], [-1, 0]], [[0, -1], [-1, 0]])
)


@dataclass(frozen=True)
class Registration:
    orientation: int  # index into ORIENTATIONS
    scale: float  # pixels per metre
    angle: float  # radians
    offset: tuple[float, float]  # pixel (u, v) of world (0, 0)
    score: float  # fit of the lines inside the light pixels: mean depth in metres capped at SCORE_CAP_M, + a little
    inside: float  # share of line points on light pixels
    uncovered: float = 0.0  # share of the region's pixels farther than COVER_M from every line

    def fit(self) -> float:
        """What picks the track among the light regions: lines deep inside a region they cover."""
        return self.score * (1.0 - self.uncovered)

    def matrix(self) -> np.ndarray:
        c, s = np.cos(self.angle), np.sin(self.angle)
        return self.scale * np.array([[c, -s], [s, c]]) @ ORIENTATIONS[self.orientation]

    def to_pixels(self, points: np.ndarray) -> np.ndarray:
        """(N, 2) world (x, z) -> (N, 2) pixel (u, v)."""
        return np.asarray(points, dtype=np.float64) @ self.matrix().T + np.asarray(self.offset)

    def to_world(self, pixels: np.ndarray) -> np.ndarray:
        return (np.asarray(pixels, dtype=np.float64) - np.asarray(self.offset)) @ np.linalg.inv(self.matrix()).T


def read_rgb(path: str | Path) -> np.ndarray:
    """(H, W, 3) int 0-255."""
    import matplotlib.image as mpimg

    im = mpimg.imread(path)[..., :3]
    return (im * 255).round().astype(int) if im.dtype.kind == "f" else im.astype(int)


def grass_mask(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (g - b >= GRASS_G_OVER_B) & (g - r >= GRASS_G_OVER_R)


def light_regions(rgb: np.ndarray, n: int = 3) -> list[np.ndarray]:
    """The n largest connected regions of light grey pixels that keep clear of the image's
    edges (BORDER_FRACTION of its size: the stands around the stadium reach them, and a
    screenshot may have a frame). register() tells which one is the track."""
    from scipy.ndimage import label

    mask = (rgb.min(-1) >= LIGHT_MIN) & (np.ptp(rgb, axis=-1) <= LIGHT_CHROMA)
    lab, _ = label(mask)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    h, w = mask.shape
    bh, bw = max(1, int(h * BORDER_FRACTION)), max(1, int(w * BORDER_FRACTION))
    sizes[np.unique(np.concatenate([lab[:bh].ravel(), lab[-bh:].ravel(), lab[:, :bw].ravel(), lab[:, -bw:].ravel()]))] = 0
    order = [k for k in np.argsort(sizes)[::-1][:n] if sizes[k] > 0]
    if not order:
        raise ValueError("no light region away from the image's edges: is this a top view of the track?")
    return [lab == k for k in order]


def register(light: np.ndarray, lines: list[np.ndarray]) -> Registration:
    """Fit the world -> pixel map; lines are (N, 2) world (x, z) points along driven paths."""
    from scipy.ndimage import distance_transform_edt, map_coordinates
    from scipy.optimize import minimize

    sdf = distance_transform_edt(light) - distance_transform_edt(~light)  # pixels, + inside
    pts = np.concatenate(lines)
    vs, us = np.nonzero(light)
    px_lo, px_hi = np.array([us.min(), vs.min()]), np.array([us.max(), vs.max()])

    def evaluate(orientation: int, p: np.ndarray, log_scale0: float) -> tuple[float, np.ndarray]:
        reg = Registration(orientation, float(np.exp(p[0])), float(p[1]), (float(p[2]), float(p[3])), 0.0, 0.0)
        uv = reg.to_pixels(pts)
        # Depth in metres at the starting scale: dividing by the fitted one would pay for shrinking.
        depth = map_coordinates(sdf, [uv[:, 1], uv[:, 0]], order=1, mode="constant", cval=-1e3) / np.exp(log_scale0)
        if abs(p[0] - log_scale0) > np.log(MAX_SCALE_CHANGE):  # shrunk into a corner of the region, or blown up
            return -1e3, depth
        clipped = np.clip(depth, -15.0, None)
        # Capped, so lines need not run down the middle; the small uncapped part breaks the tie
        # among fits that put every point past the cap (centered lines in a wide strip).
        return float(np.mean(np.minimum(clipped, SCORE_CAP_M)) + CENTERING_WEIGHT * np.mean(clipped)), depth

    best = None
    for k, f in enumerate(ORIENTATIONS):
        q = pts @ f.T  # the lines' bounding box onto the light region's
        lo, hi = q.min(0), q.max(0)
        scale = float(np.mean((px_hi - px_lo) / np.maximum(hi - lo, 1.0)))
        offset = (px_lo + px_hi) / 2 - scale * (lo + hi) / 2
        x0 = np.array([np.log(scale), 0.0, offset[0], offset[1]])
        res = minimize(lambda p: -evaluate(k, p, x0[0])[0], x0, method="Nelder-Mead",
                       options={"xatol": 1e-5, "fatol": 1e-7, "maxiter": 6000})
        score, depth = evaluate(k, res.x, x0[0])
        reg = Registration(k, float(np.exp(res.x[0])), float(res.x[1]), (float(res.x[2]), float(res.x[3])),
                           score, float(np.mean(depth > 0)))
        if best is None or reg.score > best.score:
            best = reg
    return replace(best, uncovered=_uncovered(best, us, vs, pts))


def _uncovered(reg: Registration, us: np.ndarray, vs: np.ndarray, pts: np.ndarray) -> float:
    from scipy.spatial import cKDTree

    step = max(1, len(us) // 20000)
    d, _ = cKDTree(reg.to_pixels(pts)).query(np.stack([us[::step], vs[::step]], axis=1))
    return float(np.mean(d / reg.scale > COVER_M))


def floor_pixels(rgb: np.ndarray, reg: Registration, lines: list[np.ndarray]) -> np.ndarray:
    """Non-grass pixels connected to the lines (seams between pieces closed), plus enclosed holes
    up to MAX_HOLE_M2."""
    from scipy.ndimage import binary_closing, binary_fill_holes, label

    r = max(1, int(round(CLOSE_GAPS_M / 2 * reg.scale)))
    disk = np.hypot(*np.mgrid[-r : r + 1, -r : r + 1]) <= r
    track = binary_closing(np.pad(~grass_mask(rgb), r), structure=disk)[r:-r, r:-r]
    lab, _ = label(track)
    uv = np.round(reg.to_pixels(np.concatenate(lines))).astype(int)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < rgb.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < rgb.shape[0])
    ids = np.unique(lab[uv[ok, 1], uv[ok, 0]])
    floor = np.isin(lab, ids[ids > 0])
    holes, n = label(binary_fill_holes(floor) & ~floor)
    small = np.flatnonzero(np.bincount(holes.ravel(), minlength=n + 1)[1:] <= MAX_HOLE_M2 * reg.scale**2) + 1
    return floor | np.isin(holes, small)


def wall_map_from_image(
    image: str | Path,
    line: Centerline,
    extra_lines: list[np.ndarray] = (),
    resolution: float = 0.5,
    margin_m: float = 32.0,
    meta: dict | None = None,
) -> WallMap:
    """WallMap from a top-view screenshot; extra_lines: other driven paths, (N, 2) world (x, z)."""
    rgb = read_rgb(image)
    lines = [xz(line.points), *[np.asarray(p, dtype=np.float64) for p in extra_lines]]
    reg = max((register(light, lines) for light in light_regions(rgb)), key=Registration.fit)
    floor_px = floor_pixels(rgb, reg, lines)

    vs, us = np.nonzero(floor_px)
    corners = reg.to_world(np.array([[us.min(), vs.min()], [us.min(), vs.max()],
                                     [us.max(), vs.min()], [us.max(), vs.max()]], dtype=float))
    origin = np.floor((corners.min(0) - margin_m) / resolution) * resolution
    shape = tuple(np.ceil((corners.max(0) + margin_m - origin) / resolution).astype(int))
    gx = origin[0] + (np.arange(shape[0]) + 0.5) * resolution
    gz = origin[1] + (np.arange(shape[1]) + 0.5) * resolution
    centers = np.stack(np.meshgrid(gx, gz, indexing="ij"), axis=-1).reshape(-1, 2)
    uv = np.round(reg.to_pixels(centers)).astype(int)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < rgb.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < rgb.shape[0])
    floor = np.zeros(len(centers), dtype=bool)
    floor[inside] = floor_px[uv[inside, 1], uv[inside, 0]]

    wall_map = WallMap(floor.reshape(shape), (float(origin[0]), float(origin[1])), resolution)
    on_floor = wall_map.is_floor(xz(line.points))
    off = line.s[~on_floor]
    wall_map.meta = {
        **(meta or {}),
        "source_image": Path(image).name,
        "registration": {"orientation": reg.orientation, "pixels_per_m": round(reg.scale, 5),
                         "angle_deg": round(float(np.degrees(reg.angle)), 4),
                         "offset_px": [round(reg.offset[0], 2), round(reg.offset[1], 2)],
                         "score_m": round(reg.score, 3), "lines_inside": round(reg.inside, 4),
                         "platform_uncovered": round(reg.uncovered, 4)},
        "line_points_off_floor": int((~on_floor).sum()),
        "line_off_floor_m": [round(float(off.min()), 1), round(float(off.max()), 1)] if len(off) else None,
    }
    return wall_map
