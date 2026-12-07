"""Where is the object the model pointed at? The "outline" method.

Made for the planned mounting (phone upright on the desk, side view) and for
real LiDAR depth, which is noisy and smears behind objects:
  - the object's outline comes from the colour picture (sharp), as the
    connected patch around the pointed pixel that is not desk-coloured;
  - depth is used only coarsely: to fit the desk surface, to learn the desk's
    colour, and to keep the patch within 8 cm of the pointed spot's distance;
  - the position comes from geometry: the lowest outline pixels are where the
    object touches the desk, so their rays meet the desk surface at known
    points (no object depth needed). The object's centre is one half-width
    further along the line of sight, the half-width taken from how wide the
    outline looks. Exact for cylinders and for square blocks seen face-on or
    corner-on.
It does not matter which face of the object the point is on.
"""
import numpy as np

import desk_sim as sim


def fit_desk(points, max_range=1.5, seed=0):
    """Plane z = a x + b y + c through the desk: the flat surface that holds
    the most points within max_range of the camera's scene (walls, the arm and
    the far background are ignored). Tries random triples of points, keeps the
    plane most points agree with, then refits it to those points."""
    p = points[::6, ::6].reshape(-1, 3)
    p = p[np.isfinite(p).all(axis=1)]
    p = p[np.linalg.norm(p - np.median(p, axis=0), axis=1) < max_range]
    rng = np.random.default_rng(seed)
    best, best_count = None, -1
    for _ in range(200):
        q = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(q[1] - q[0], q[2] - q[0])
        if abs(n[2]) < 0.5 * np.linalg.norm(n) or np.linalg.norm(n) < 1e-12:
            continue                      # not a roughly level surface
        n = n / np.linalg.norm(n)
        count = (np.abs((p - q[0]) @ n) < 0.004).sum()
        if count > best_count:
            best, best_count = (n, q[0]), count
    n, q0 = best
    keep = p[np.abs((p - q0) @ n) < 0.004]
    A = np.c_[keep[:, 0], keep[:, 1], np.ones(len(keep))]
    coef, *_ = np.linalg.lstsq(A, keep[:, 2], rcond=None)
    return coef


def outline(camera, data, picture, depth, u, v, colour_gap=45, depth_gate=0.08, shadow_proof=False):
    """Simulator camera. Returns (centre xyz on the desk, details) or (None, reason)."""
    cam = data.cam(camera.model.camera("head").id).xpos

    def ray(px, py):
        return camera.pixel_to_world(data, px + 0.5, py + 0.5, 1.0) - cam

    return outline_core(picture, depth, camera.world_points(data, depth), cam, ray, u, v,
                        colour_gap, depth_gate, shadow_proof)


def outline_core(picture, depth, points, cam, ray, u, v, colour_gap=45, depth_gate=0.08,
                 shadow_proof=False):
    """Any camera. picture: (H, W, 3) colour; depth: (H, W) distance along the
    viewing axis; points: (H, W, 3) position of every pixel in a frame whose z
    axis points up; cam: camera position in that frame; ray(px, py): viewing
    direction of a pixel in that frame. Returns (centre, details) or (None, reason);
    details has the outline as details["mask"]."""
    H, W = depth.shape
    a, b, c = fit_desk(points)
    height = points[..., 2] - (points[..., 0] * a + points[..., 1] * b + c)
    desk = np.abs(height) < 0.004
    if desk.sum() < 500:
        return None, "no desk surface found"
    desk_colour = np.median(picture[desk][::7].astype(int), axis=0)
    ui, vi = int(np.clip(u, 0, W - 1)), int(np.clip(v, 0, H - 1))
    near = np.median(depth[max(vi - 4, 0):vi + 5, max(ui - 4, 0):ui + 5])
    if shadow_proof:
        # A shadow on the desk is the desk's own colour, only darker. So a pixel
        # counts as desk if its colour balance matches the desk's and it is
        # between half as bright and a little brighter than the desk.
        rgb = picture.astype(float)
        total = rgb.sum(axis=-1) + 1e-6
        balance = np.abs(rgb / total[..., None] - desk_colour / desk_colour.sum()).sum(axis=-1)
        bright = total / desk_colour.sum()
        not_desk = (balance > 0.06) | (bright < 0.5) | (bright > 1.25)
    else:
        not_desk = np.abs(picture.astype(int) - desk_colour).sum(axis=-1) > colour_gap
    candidate = not_desk & (np.abs(depth - near) < depth_gate)
    if not candidate[vi, ui]:
        # The point may sit on a desk-coloured part of the object (a white
        # sticker on a white desk). Move to the nearest non-desk pixel close by.
        reach = 30
        r0, c0 = max(vi - reach, 0), max(ui - reach, 0)
        rr, cc = np.nonzero(candidate[r0:vi + reach + 1, c0:ui + reach + 1])
        if not len(rr):
            return None, "the pointed pixel looks like bare desk"
        k = np.argmin((rr + r0 - vi) ** 2 + (cc + c0 - ui) ** 2)
        vi, ui = int(rr[k] + r0), int(cc[k] + c0)
    mask = np.zeros_like(candidate)
    stack = [(vi, ui)]
    mask[vi, ui] = True
    while stack:
        r, col = stack.pop()
        for rr, cc in ((r + 1, col), (r - 1, col), (r, col + 1), (r, col - 1)):
            if 0 <= rr < H and 0 <= cc < W and candidate[rr, cc] and not mask[rr, cc]:
                mask[rr, cc] = True
                stack.append((rr, cc))
    if mask.sum() < 30:
        return None, "outline too small"
    normal = np.array([-a, -b, 1.0])
    # "Down" in the picture = the direction in which the desk gets closer.
    # Each outline pixel's ray is followed to the desk surface; the object
    # touches the desk at the nearest of those points along the line of sight.
    rows, cols = np.nonzero(mask)
    edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
    er, ec = np.nonzero(edge)
    dirs = np.array([ray(x, y) for y, x in zip(er, ec)])
    flat = dirs[:, :2] / np.linalg.norm(dirs[:, :2], axis=1, keepdims=True)
    # Line of sight to the object: halfway between its leftmost and rightmost edge rays.
    mean = flat.mean(axis=0) / np.linalg.norm(flat.mean(axis=0))
    side = flat @ np.array([-mean[1], mean[0]])
    left, right = flat[side.argmax()], flat[side.argmin()]
    sight = (left + right) / np.linalg.norm(left + right)
    half_angle = np.arccos(np.clip(left @ right, -1, 1)) / 2
    going_down = dirs @ normal < -1e-6
    t = (c - cam @ normal) / (dirs[going_down] @ normal)
    ground = cam + dirs[going_down] * t[:, None]
    front = np.percentile((ground[:, :2] - cam[:2]) @ sight, 2)       # nearest touching point
    radius = front * np.sin(half_angle) / (1 - np.sin(half_angle))
    xy = cam[:2] + sight * (front + radius)
    centre = np.array([xy[0], xy[1], a * xy[0] + b * xy[1] + c])
    return centre, {"pixels": int(mask.sum()), "half_width_mm": 1000 * radius, "mask": mask,
                    "front_mm": 1000 * front, "top_mm": 1000 * float(np.percentile(height[mask], 98)),
                    "plane": (a, b, c)}


# ---------------------------------------------------------------------------
# Version 2: "what is object" comes from height above the desk (LiDAR), colour
# only removes what is not object. Written after the real cube capture, where
# colour alone took shadows as object and missed white stickers on a white desk.

def _connected(mask, r0, c0):
    H, W = mask.shape
    out = np.zeros_like(mask)
    stack = [(r0, c0)]
    out[r0, c0] = True
    while stack:
        r, col = stack.pop()
        for rr, cc in ((r + 1, col), (r - 1, col), (r, col + 1), (r, col - 1)):
            if 0 <= rr < H and 0 <= cc < W and mask[rr, cc] and not out[rr, cc]:
                out[rr, cc] = True
                stack.append((rr, cc))
    return out


def _hull_mask(mask):
    """Fills the smallest convex shape around the True pixels."""
    from PIL import Image, ImageDraw
    edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
    pts = sorted(set(zip(*np.nonzero(edge)[::-1])))          # (x, y)
    if len(pts) < 3:
        return mask

    def half(points):
        chain = []
        for p in points:
            while len(chain) >= 2 and ((chain[-1][0] - chain[-2][0]) * (p[1] - chain[-2][1])
                                       - (chain[-1][1] - chain[-2][1]) * (p[0] - chain[-2][0])) <= 0:
                chain.pop()
            chain.append(p)
        return chain[:-1]

    polygon = [(int(x), int(y)) for x, y in half(pts) + half(pts[::-1])]
    image = Image.new("1", mask.shape[::-1], 0)
    ImageDraw.Draw(image).polygon(polygon, fill=1, outline=1)
    return np.asarray(image, bool)


def outline_v2(camera, data, picture, depth, u, v, **options):
    """Simulator camera."""
    cam = data.cam(camera.model.camera("head").id).xpos

    def ray(px, py):
        return camera.pixel_to_world(data, px + 0.5, py + 0.5, 1.0) - cam

    return outline_v2_core(picture, depth, camera.world_points(data, depth), cam, ray, u, v, **options)


def outline_v2_core(picture, depth, points, cam, ray, u, v, min_height=0.012, colour_gap=45,
                    depth_gate=0.08):
    """Same inputs and outputs as outline_core.
    1. raised = pixels more than min_height above the desk, near the pointed
       spot's distance; take the connected raised patch at the pointed pixel
       (the object, plus any depth smear behind it).
    2. Inside that patch keep the pixels that are not desk-coloured. Smear is
       desk seen at the wrong depth, so it is desk-coloured and drops out;
       shadows are not raised, so they were never in.
    3. Fill the smallest convex shape around what is left, which puts back
       desk-coloured parts of the object that are inside it (white stickers).
    4. Position: the object's nearest raised points along the line of sight
       give its front; half its apparent width is added, as in version 1."""
    H, W = depth.shape
    a, b, c = fit_desk(points)
    height = points[..., 2] - (points[..., 0] * a + points[..., 1] * b + c)
    desk = np.abs(height) < 0.004
    if desk.sum() < 500:
        return None, "no desk surface found"
    desk_colour = np.median(picture[desk][::7].astype(int), axis=0)
    ui, vi = int(np.clip(u, 0, W - 1)), int(np.clip(v, 0, H - 1))
    near = np.median(depth[max(vi - 4, 0):vi + 5, max(ui - 4, 0):ui + 5])
    raised = (height > min_height) & (np.abs(depth - near) < depth_gate)
    if not raised[vi, ui]:
        reach = 30
        r0, c0 = max(vi - reach, 0), max(ui - reach, 0)
        rr, cc = np.nonzero(raised[r0:vi + reach + 1, c0:ui + reach + 1])
        if not len(rr):
            return None, "nothing stands above the desk at the pointed pixel"
        k = np.argmin((rr + r0 - vi) ** 2 + (cc + c0 - ui) ** 2)
        vi, ui = int(rr[k] + r0), int(cc[k] + c0)
    patch = _connected(raised, vi, ui)
    sure = patch & (np.abs(picture.astype(int) - desk_colour).sum(axis=-1) > colour_gap)
    if sure.sum() < 30:
        sure = patch                      # an object of the desk's own colour: height is all we have
    mask = _hull_mask(sure) & (patch | sure)
    if mask.sum() < 30:
        return None, "outline too small"
    normal = np.array([-a, -b, 1.0])
    edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
    er, ec = np.nonzero(edge)
    dirs = np.array([ray(x, y) for y, x in zip(er, ec)])
    flat = dirs[:, :2] / np.linalg.norm(dirs[:, :2], axis=1, keepdims=True)
    mean = flat.mean(axis=0) / np.linalg.norm(flat.mean(axis=0))
    side = flat @ np.array([-mean[1], mean[0]])
    left, right = flat[side.argmax()], flat[side.argmin()]
    sight = (left + right) / np.linalg.norm(left + right)
    half_angle = np.arccos(np.clip(left @ right, -1, 1)) / 2
    front = np.percentile((points[mask][:, :2] - cam[:2]) @ sight, 5)
    radius = front * np.sin(half_angle) / (1 - np.sin(half_angle))
    xy = cam[:2] + sight * (front + radius)
    centre = np.array([xy[0], xy[1], a * xy[0] + b * xy[1] + c])
    return centre, {"pixels": int(mask.sum()), "half_width_mm": 1000 * radius, "mask": mask,
                    "front_mm": 1000 * front, "top_mm": 1000 * float(np.percentile(height[mask], 98)),
                    "plane": (a, b, c)}
