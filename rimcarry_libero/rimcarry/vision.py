"""Project segmented dishes in the agent and hand RGB images into the arm frame."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

# Intrinsics and poses from LIBERO tabletop and robosuite Panda descriptions.
CENTER = 127.5
TABLE = 0.900
CAM = np.array([0.6586131746834771, 0, 1.6103500240372423])
AXES = Rotation.from_quat(
    [0.3048497438430786, 0.30484986305236816, 0.6380177736282349, 0.6380177736282349]
).as_matrix()
FRONT = (CAM, AXES, 128 / np.tan(np.pi / 8))


class DetectionError(ValueError):
    """The expected foreground is missing from the calibrated view."""


def lift(uv, z, camera=FRONT):
    loc, r, f = camera
    uv = np.asarray(uv)
    x = (uv[..., 0] - CENTER) / f
    y = (CENTER - uv[..., 1]) / f
    direction = np.stack([x, y, -np.ones_like(x)], axis=-1) @ r.T
    return loc + direction * ((z - loc[2]) / direction[..., 2])[..., None]


def project(xyz, camera=FRONT):
    loc, r, f = camera
    p = (np.asarray(xyz) - loc) @ r
    return CENTER + np.stack([-p[..., 0], p[..., 1]], axis=-1) * f / p[..., 2:]


def wrist(ob):
    m = Rotation.from_quat(ob["robot0_eef_quat"]).as_matrix()
    return (
        ob["robot0_eef_pos"] + m @ np.array([0.05, 0, -0.097]),
        m @ np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, -1]]),
        128 / np.tan(75 * np.pi / 360),
    )


def dishes(img):
    r, g, b = img.astype(np.float32).transpose(2, 0, 1)
    mask = ((r - g > 25) & (g - b < 18) & (r > 93) & (b > 54)).astype(np.uint8)
    c = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    cnt = cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    matches = []
    for q in cnt:
        if len(q) < 24 or cv2.contourArea(q) < 170:
            continue
        center, axes, _ = cv2.fitEllipse(q)
        if min(axes) > 16 and max(axes) < 95:
            matches.append((cv2.contourArea(q), np.array(center)))
    if not matches:
        raise DetectionError("No plate ring")
    return max(matches, key=lambda p: p[0])[1]


def ceramic(img):
    col = img.astype(np.float32)
    gray = col.mean(axis=2)
    r, g, b = col.transpose(2, 0, 1)
    grain = np.minimum(93, np.abs(cv2.Laplacian(gray, cv2.CV_32F)))
    blue = (b >= r + 1) & (b <= r + 10) & (g - r <= 8) & (b - g >= -1) & (gray > 56) & (gray < 215)
    return (blue * (0.38 + grain * 0.011)).astype(np.float32), grain, gray


def candidates(img):
    score, lap, gray = ceramic(img)
    heat = cv2.GaussianBlur(score, (0, 0), 5.1)
    ys, xs = np.where((heat == cv2.dilate(heat, np.ones((19, 19), np.uint8))) & (heat > 0.275))
    results = []
    for x, y in zip(xs, ys, strict=True):
        if y < 79:
            continue
        s = (slice(y - 7, y + 8), slice(max(0, x - 8), x + 9))
        # Fine speckle on the dark bowl distinguishes it from the smooth ramekin.
        quality = np.median(lap[s]) - 0.6 * np.percentile(gray[s], 92)
        results.append((float(quality), np.array([float(x), float(y)])))
    return sorted(results, key=lambda k: k[0], reverse=True)


def locate(obs):
    lang = obs["language"].lower()
    img = obs["agentview_image"][::-1]
    plate = dishes(img)
    stem = candidates(img)
    if not stem:
        raise DetectionError("No cups")
    bowls = [v for _, v in stem[:2]]
    anchor = stem[-1][1]
    support = 0.0

    def closest(p):
        return min(bowls, key=lambda v: np.linalg.norm(v - p))

    if "between" in lang:
        uv = closest((plate + anchor) / 2)
    elif "next to the ramekin" in lang:
        uv = closest(anchor)
    elif "on the ramekin" in lang:
        uv = min(bowls, key=lambda v: v[1])
        support = 0.042
    elif "center" in lang:
        uv = closest(project([0.0, 0.0, TABLE + 0.05]))
    elif "cookie" in lang:
        # The low, warm-colored box has printed texture on top.
        uv = max(bowls, key=lambda v: v[1])
        support = 0.019 if "on the cookie" in lang else 0.0
    elif "drawer" in lang:
        uv = max(bowls, key=lambda v: v[1])
        support = 0.16
    elif "cabinet" in lang:
        uv = min(bowls, key=lambda v: v[0])
        support = 0.22
    elif "stove" in lang:
        uv = max(bowls, key=lambda v: v[0])
        support = 0.031
    elif "plate" in lang:
        uv = closest(plate)
    else:
        raise DetectionError(lang)
    center = lift(uv, TABLE + 0.051 + support)
    goal = lift(plate, TABLE + 0.019)
    return center, goal


def fit_rim(obs, prior):
    rgb = obs["robot0_eye_in_hand_image"][::-1].astype(np.float32)
    r, g, b = rgb.transpose(2, 0, 1)
    ys, xs = np.where((g - b > 27) & (r - b > 27) & (np.abs(r - g) < 14) & (g > 93))
    if len(xs) < 10:
        return prior
    cam = wrist(obs)
    p = lift(np.stack([xs, ys], axis=-1), prior[2], cam)
    grain = ceramic(rgb)[0]
    peak = cv2.GaussianBlur(grain, (0, 0), 12.0)
    iy, ix = np.indices(peak.shape)
    center = project(prior, cam)
    peak *= np.square(ix - center[0]) + np.square(iy - center[1]) < 56**2
    cy, cx = np.unravel_index(np.argmax(peak), peak.shape)
    coarse = lift([cx, cy], prior[2], cam)
    rays = p[:, :2] - coarse[:2]
    rd = np.linalg.norm(rays, axis=1)
    chosen = (rd > 0.034) & (rd < 0.077)
    if np.sum(chosen) < 15:
        return prior
    for limit in [0.010, 0.006, 0.004, 0.003, 0.0025]:
        v = rays[chosen]
        if len(v) < 13:
            return prior
        q = np.linalg.lstsq(np.c_[2 * v, np.ones(len(v))], np.square(v).sum(axis=1), rcond=None)[0]
        rad = np.sqrt(max(0, q[2] + np.dot(q[:2], q[:2])))
        chosen = np.abs(np.linalg.norm(rays - q[:2], axis=1) - rad) < limit
    if not 0.043 < rad < 0.069 or np.linalg.norm(q[:2]) > 0.027:
        return prior
    xyz = coarse.copy()
    xyz[:2] += q[:2]
    origin = cam[0]
    z = origin[2] + (xyz[2] - origin[2]) * 0.0550 / rad
    z = np.clip(z, prior[2] - 0.022, prior[2] + 0.012)
    return origin + (xyz - origin) * ((z - origin[2]) / (xyz[2] - origin[2]))
