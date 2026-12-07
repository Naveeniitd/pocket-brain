#!/usr/bin/env python3
"""A more real-looking picture of the simulator: MuJoCo's physically based renderer (Filament).

  .venv/bin/python sim/render_real.py            -> build/sim/render-compare.png
                                                    (classic | Filament | Filament in a real room, phone view and outside view)

`dress(xml)` puts any of our scenes into a photographed room: the photo lights it and is the background, the desk gets an oak surface
(files in sim/assets/polyhaven, CC0). Strength: ROBOT_ROOM_LUX (30000), ROBOT_WINDOW_LUX (25000).

`Real(model)` gives pictures like `mujoco.Renderer` does (`.picture(data, camera_name, width, height)`), drawn with Filament
(soft shadows, tone mapping; image lights and real materials can be added to the model). Usage follows the example in MuJoCo's
own documentation (python.rst, "Filament Rendering"). The classic renderer stays the one of record until the tests are re-run with this.
"""
import os
import sys
import time

import mujoco
import numpy as np
from mujoco import mjrf
from mujoco.rendering.filament import model_scene, renderer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ASSETS = os.path.join(HERE, "assets", "polyhaven")
ROOM, OAK = "small_empty_room_1_1k", "oak_veneer_01"
ROOM_LUX = float(os.environ.get("ROBOT_ROOM_LUX") or 30000)     # strength of the room light (Filament's unit for image lights)
WINDOW_LUX = float(os.environ.get("ROBOT_WINDOW_LUX") or 25000) # extra light from the window's direction: it is what casts shadows


def window_direction():
    """Where the room photo is brightest (its window), as a direction in the simulator's world: light for shadows comes from there."""
    import cv2
    import numpy as np
    pano = cv2.imread(os.path.join(ASSETS, ROOM + ".hdr"), cv2.IMREAD_UNCHANGED).sum(2)
    h, w = pano.shape
    lat = (np.arange(h) + 0.5) / h * np.pi
    lon = (np.arange(w) + 0.5) / w * 2 * np.pi - np.pi
    weight = np.where(pano > np.percentile(pano, 99), pano, 0) * np.sin(lat)[:, None]
    d = np.array([(weight * np.sin(lat)[:, None] * np.cos(lon)).sum(), (weight * np.sin(lat)[:, None] * np.sin(lon)).sum(),
                  (weight * np.cos(lat)[:, None]).sum()])
    d = d / np.linalg.norm(d)
    # this room's window sits at eye height (measured direction is level); daylight through a window falls downward onto a desk,
    # so the shadow light is tilted to 40 degrees above the desk. This tilt is our assumption, not something read from the photo.
    flat = np.hypot(d[0], d[1])
    tilt = np.radians(40)
    return np.array([d[0] / flat * np.cos(tilt), d[1] / flat * np.cos(tilt), np.sin(tilt)])


def dress(xml, lux=None):
    """The same scene with a real room around it: the room photo as light and background, an oak surface on the desk.
    The oak colour picture is declared "linear": measured 2026-12-06, with "sRGB" the desk came out darkened twice (blue 7 of 255
    where the picture has 87); with "linear" the desk keeps the picture's tint. Only looks change (asset, light, the desk's material); bodies, sizes and physics stay as they are.
    Files: `sim/make_light.py` makes the light and background from the photo; the oak pictures are converted to PNG here once."""
    import cv2
    for part, colour in (("diff", 1), ("nor_gl", 1), ("rough", 0)):
        png = os.path.join(ASSETS, f"{OAK}_{part}_1k.png")
        if not os.path.exists(png):
            cv2.imwrite(png, cv2.imread(png[:-3] + "jpg", colour))
    if not os.path.exists(os.path.join(ASSETS, ROOM + "_light.ktx")):
        import make_light
        make_light.make(os.path.join(ASSETS, ROOM + ".hdr"))
    a = ASSETS
    import re
    for old in (r'<texture type="skybox"[^>]*/>', r'<texture name="desk"[^>]*/>', r'<material name="desk"[^>]*/>'):
        xml = re.sub(old, "", xml, count=1)             # the plain sky and desk go; everything else in the scene stays
    asset = f"""<texture type="skybox" file="{a}/{ROOM}_sky.png" gridsize="1 6" gridlayout="RLUDFB"/>
    <texture name="room" type="2d" file="{a}/{ROOM}_light.ktx"/>
    <texture name="oak" type="2d" file="{a}/{OAK}_diff_1k.png" colorspace="linear"/>
    <texture name="oak_n" type="2d" file="{a}/{OAK}_nor_gl_1k.png" colorspace="linear"/>
    <texture name="oak_r" type="2d" file="{a}/{OAK}_rough_1k.png" colorspace="linear"/>
    <material name="desk" texrepeat="1.6 1.6" texuniform="true"><layer texture="oak" role="rgb"/>
      <layer texture="oak_n" role="normal"/><layer texture="oak_r" role="roughness"/></material>"""
    xml = xml.replace("<asset>", "<asset>" + asset, 1)
    wx, wy, wz = window_direction()
    lights = (f'<worldbody>\n    <light type="image" texture="room" intensity="{lux or ROOM_LUX}"/>\n'
              f'    <light type="directional" pos="{wx} {wy} {wz}" dir="{-wx} {-wy} {-wz}" intensity="{WINDOW_LUX}" castshadow="true"/>')
    return xml.replace("<worldbody>", lights, 1)


class Real:
    def __init__(self, model):
        self.model = model
        self.ctx = mjrf.Context(mjrf.ContextConfig())
        self.r = renderer.Renderer(self.ctx)
        self.ms = model_scene.ModelScene(self.ctx, model, self.r.scene("scn"))
        self.buffers = {}

    def picture(self, data, camera, width, height):
        key = (width, height)
        if key not in self.buffers:
            self.buffers[key] = np.empty((height, width, 3), dtype=np.uint8)
            self.r.target(f"out{width}x{height}", self.buffers[key])
        self.ms.update(data)
        cam = camera                                # a camera's name, or a free mujoco.MjvCamera
        if isinstance(camera, str):
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(self.model, cam)
            cam.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
            cam.fixedcamid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        view = renderer.View(scene="scn", target=f"out{width}x{height}", camera=mujoco.mjv_camera2GLCamera(self.model, data, cam))
        self.r.render([view])
        return self.buffers[key].copy()


if __name__ == "__main__":
    from PIL import Image, ImageDraw
    import objects
    import robot_v3 as bot

    bot.set_parts("prototype")
    things = [objects.thing("pen", 0.34, 0.10, 0.5), objects.thing("eraser", 0.30, -0.10, 1.2),
              objects.thing("glue stick", 0.44, -0.02), objects.thing("small bottle", 0.46, 0.14),
              objects.thing("mug", 0.56, 0.16), objects.thing("water bottle", 0.60, -0.10)]
    model, data = bot.build(things)
    mujoco.mj_forward(model, data)
    for _ in range(300):
        mujoco.mj_step(model, data)
    real = Real(model)
    plain_xml = bot.xml
    bot.xml = lambda *a, **k: dress(plain_xml(*a, **k))          # same robot and things, dressed
    model2, data2 = bot.build(things)
    bot.xml = plain_xml
    data2.qpos[:], data2.qvel[:], data2.ctrl[:] = data.qpos, data.qvel, data.ctrl
    mujoco.mj_forward(model2, data2)
    room = Real(model2)
    tiles = []
    for cam, w, h in (("phone", bot.PHONE_W, bot.PHONE_H), ("outside", 1280, 960)):
        classic = mujoco.Renderer(model, h, w)
        classic.update_scene(data, camera=cam)
        a = classic.render()
        start = time.time()
        b = real.picture(data, cam, w, h)
        ms = (time.time() - start) * 1000
        start = time.time()
        for _ in range(20):
            real.picture(data, cam, w, h)
        print(f"{cam}: {w}x{h}  Filament first picture {ms:.0f} ms, then {(time.time() - start) / 20 * 1000:.1f} ms each; "
              f"mean brightness classic {a.mean():.0f}, Filament {b.mean():.0f}")
        c = room.picture(data2, cam, w, h)
        start = time.time()
        for _ in range(20):
            room.picture(data2, cam, w, h)
        print(f"{cam}: with room light and oak desk {(time.time() - start) / 20 * 1000:.1f} ms each; mean brightness {c.mean():.0f}")
        Image.fromarray(c).save(os.path.join(HERE, "..", "build", "sim", f"render-room-{cam}.png"))
        row = Image.new("RGB", (w * 3 + 20, h), "white")
        for i, (pic, label) in enumerate(((a, "classic renderer"), (b, "Filament renderer"), (c, "Filament + room photo as light + oak desk"))):
            row.paste(Image.fromarray(pic), (i * (w + 10), 0))
            ImageDraw.Draw(row).text((i * (w + 10) + 12, 10), label, fill="black")
        tiles.append(row.resize((2400, int(row.height * 2400 / row.width))))
    sheet = Image.new("RGB", (2400, sum(t.height for t in tiles) + 10), "white")
    y = 0
    for t in tiles:
        sheet.paste(t, (0, y))
        y += t.height + 10
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "sim", "render-compare.png")
    sheet.save(out)
    print(out)
