# Soft gripper concept for picking the cabbage

A concept end effector the UR5e could use to pick the inspected cabbage off the
conveyor once the sensors have measured it. It isn't simulated, just a CAD
starting point.

| file | what |
|---|---|
| `cabbage_soft_gripper.step` | the gripper assembly, 12 named solids, mm |
| `cabbage_soft_gripper_with_cabbage.step` | the same, plus the reference cabbage head |
| `make_soft_gripper.py` | the parametric model that writes both (needs `pip install build123d`) |

![Gripper, flange up](preview_iso.png)

![Section through two fingers, with the cabbage](preview_section.png)

**Frame.** z = 0 is the tool-flange face; +z is `tool0`'s z, pointing out of the
flange (straight down while picking).

**Parts, from the flange out**

- *Flange adapter*: ISO 9409-1-50-4-M6 (UR e-series): 4 × M6 counterbored on a
  50 mm circle, a 6 mm dowel and a 31.5 mm spigot.
- *Manifold body*: Ø100 mm, a G1/8 inlet feeding a ring gallery and four M5
  outlets, one per finger.
- *Palm*: cross plate carrying the finger clamps on a 108 mm radius.
- *Palm pad*: 16 mm foam ring that lands on the cabbage's flat top and sets the
  grasp height.
- *Soft fingers (4)*: silicone bellows actuators (PneuNet style), 120 mm long,
  25 mm wide, eight chambers that taper from 18 mm to 12 mm deep, a 4 mm
  strain-limiting inner layer with grip ridges, and a shared internal air
  channel. When the chambers are inflated the outer side stretches and the
  inner layer doesn't, so each finger curls inward under the head's widest point.
- *Finger clamps (4)*: rigid blocks that grip each finger's root, with an M5
  push-in port into the finger's channel.

**Fit to the cabbage.** With the pad on the flat top, the head's widest point
(Ø190 mm) is 85 mm below the pad, the relaxed fingers clear it by 13 mm, and the
fingertips stop 18 mm above the belt. The 70 mm window through the middle
leaves room for the ultrasonic + IR bracket, so the sensors can keep ranging
the cabbage on the approach.

Not modelled: tubing, fasteners, the internal drillings between the gallery and
the outlets, and the fingers' inflated pose.
