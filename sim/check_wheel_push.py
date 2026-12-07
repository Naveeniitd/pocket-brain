"""Check: what the simulated wheels can push (robot driven at full command into a wall, arm carrying 100 g).
    .venv/bin/python sim/check_wheel_push.py
Prints the wall force, wheel load, wheel speed and motor torque; expected when torque-limited: 2 x WHEEL_TORQUE / WHEEL_R."""

import sys, math
sys.path.insert(0, "sim")
import numpy as np, mujoco
import robot_v3 as bot
bot.set_parts("prototype")
for back in (0.030, 0.0):
    bot.WHEEL_BACK = back
    orig = bot.xml
    def xml(b=(), payload=0.0):
        t = orig(b, payload)
        return t.replace('<camera name="outside"', '<geom name="wall" type="box" pos="0.25 0 0.05" size="0.01 0.3 0.05" contype="1" conaffinity="1"/><camera name="outside"')
    bot.xml = xml
    model, data = bot.build(arm=np.array(bot.arm_angles(*bot.CARRY_AT, 0.09)), nod=math.radians(50), payload=0.1)
    bot.xml = orig
    bot.step(model, data, 0.3)
    bot.wheels(data, 12, 12)
    wall = model.geom("wall").id
    f6 = np.zeros(6)
    for t in range(8):
        bot.step(model, data, 0.25)
        push, wheelN = 0.0, 0.0
        for i in range(data.ncon):
            c = data.contact[i]
            mujoco.mj_contactForce(model, data, i, f6)
            if wall in (c.geom1, c.geom2):
                push += f6[0]
            if {model.geom(c.geom1).name, model.geom(c.geom2).name} & {"wheel_l", "wheel_r"}:
                wheelN += f6[0]
        wl = data.qvel[model.joint("wheel_l").dofadr[0]]
        act = data.actuator_force[model.actuator("wheel_l").id]
        print(f"axle back {back*1000:.0f} mm t={0.3+0.25*(t+1):.2f}s  wall push {push:.2f} N  wheel load {wheelN:.2f} N  wheel_l {wl:.2f} rad/s  motor torque {act:.3f} N.m  x {data.body('base').xpos[0]:.3f}")
    print("expected if torque-limited: 2 x 0.05 / 0.0215 = 4.65 N; friction limit = 1.0 x wheel load")
