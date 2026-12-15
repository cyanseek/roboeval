"""Visual rim grasp and placement using only sensed pose, images and language."""

import numpy as np

if __package__:
    from . import vision
else:
    import vision


def run(arm):
    estimate, dish = vision.locate(arm.obs)
    arm.note.update(bowl=estimate, dish=dish)
    z = max(1.129, estimate[2] + 0.127)
    yield from arm.move(
        "inspect", np.r_[estimate[:2] - [0.050, 0], z], -1, margin=0.003, settle=1, limit=31
    )
    rim = vision.fit_rim(arm.obs, estimate)
    side = 1 if rim[1] < 0.08 else -1
    edge = np.array([0.0, side * 0.047, -0.024])
    narrow = any(word in arm.obs["language"] for word in ("drawer", "next to the ramekin"))
    # An angled grip clears the drawer lip and helps avoid the neighboring
    # cup when the requested bowl stands very close to the ramekin.
    yaw = 0.62 if narrow else 0.0
    pre = rim + edge * [0, np.cos(yaw), 1] - [edge[1] * np.sin(yaw), 0, 0]
    arm.note.update(rim=rim, pre=pre)
    yield from arm.move("align", pre + [0.0, 0.0, 0.074], -1, margin=0.005, limit=26, yaw=yaw)
    if narrow:
        # Hold the intermediate aperture during the descent.
        yield from arm.move("narrow", pre + [0.0, 0.0, 0.074], 1, minimum=5, limit=5, yaw=yaw)
    yield from arm.move(
        "engage",
        pre,
        0 if narrow else -1,
        speed=0.021,
        margin=0.0025,
        limit=29 if narrow else 24,
        yaw=yaw,
    )
    yield from arm.move("close", pre, 1.0, minimum=13, limit=14, yaw=yaw)
    rise = pre + [0.0, 0.0, 0.075]
    if "drawer" in arm.obs["language"]:
        # Pull the far edge clear of the cabinet top before lifting.
        shift = np.array([0.008, 0.017, 0.0])
        yield from arm.move(
            "slide", pre + shift + [0, 0, 0.003], 1, speed=0.011, margin=0.003, limit=10, yaw=yaw
        )
        rise += shift
    yield from arm.move("raise", rise, 1.0, speed=0.018, margin=0.005, limit=20, yaw=yaw)
    drop = dish + edge + [0.0, 0.0, 0.052]
    if rise[2] > 1.18:
        # Clear the tall support first. Then bleed off height during transit,
        # leaving time to settle the bowl against the dish before releasing it.
        clear = rise + (drop - rise) * [0.31, 0.31, 0]
        yield from arm.move("clear", clear, 1, speed=0.041, margin=0.012, limit=16)
        yield from arm.move("carry", np.r_[drop[:2], 1.082], 1, speed=0.041, margin=0.008, limit=36)
        yield from arm.move(
            "lower", drop + [0.0, 0.0, 0.008], 1, speed=0.028, margin=0.004, limit=44
        )
    else:
        yield from arm.move(
            "carry", np.r_[drop[:2], max(1.046, rise[2])], 1.0, speed=0.041, margin=0.006, limit=47
        )
        yield from arm.move(
            "lower", drop + [0.0, 0.0, 0.013], 1.0, speed=0.027, margin=0.004, limit=34
        )
    yield from arm.move("open", drop, -1.0, minimum=13, limit=15)
    yield from arm.move("depart", drop + [0.0, 0.0, 0.090], -1.0, minimum=10, limit=15)
