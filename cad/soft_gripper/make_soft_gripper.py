#!/usr/bin/env python3
"""
Concept model of a soft gripper for picking the cabbage off the conveyor.

Writes, next to this script:

  cabbage_soft_gripper.step              the gripper on its own (assembly, mm)
  cabbage_soft_gripper_with_cabbage.step the same with a reference cabbage head in it

Frame: z = 0 is the UR5e tool-flange face and +z is tool0's z axis, out of the
flange (straight down while picking). Everything is in millimetres.

Stack, from the flange out:
  flange adapter   ISO 9409-1-50-4-M6 (UR e-series): 4x M6 on a 50 mm circle,
                   6 mm dowel, 31.5 mm spigot; 12 mm aluminium
  manifold body    100 mm across, one G1/8 air inlet, four outlets to the fingers
  palm             cross-shaped plate carrying the four finger clamps
  palm pad         foam ring that lands on the cabbage's flat top
  fingers (4)      silicone bellows ("PneuNet") actuators; air in the chambers
                   bends them inward because the inner strain-limiting layer
                   does not stretch, so they curl under the head's widest point
  finger clamps    rigid blocks gripping each finger's root, with an M5 port

The middle of the stack is open (70 mm window) so the ultrasonic + IR bracket
can sit in the palm and keep ranging the cabbage on the approach.

Needs build123d (pip install build123d). Not used by the ROS packages.
"""

import math
import pathlib

from build123d import (Align, Axis, Box, Color, Compound, Cylinder, export_step, make_face,
                       Polyline, Pos, revolve, Rot, Solid)

HERE = pathlib.Path(__file__).resolve().parent

# The cabbage (from ur_fusion_description/scripts/make_cabbage_meshes.py), in mm.
CABBAGE_HEIGHT = 150.0
CABBAGE_RADIUS = 95.0
CABBAGE_BULGE_Z = 65.0      # widest point, above the cabbage's base
CABBAGE_FLAT_RADIUS = 60.0  # flat top
CABBAGE_BASE_RADIUS = 30.0

# Stack heights along tool z.
ADAPTER_T = 12.0
BODY_T = 36.0
PALM_T = 10.0
PAD_T = 16.0
BODY_TOP = ADAPTER_T                 # 12
PALM_TOP = BODY_TOP + BODY_T         # 48
PALM_BOTTOM = PALM_TOP + PALM_T      # 58
CABBAGE_TOP = PALM_BOTTOM + PAD_T    # 74: where the pad meets the flat top

WINDOW = 70.0                        # open middle for the sensor bracket

# Fingers.
FINGERS = 4
FINGER_INNER_RADIUS = 108.0          # inner (gripping) face, 13 mm clear of the head
FINGER_OPEN_TILT = 0.0               # relaxed PneuNets hang straight [deg]
FINGER_LENGTH = 120.0
FINGER_WIDTH = 25.0
STRAIN_T = 4.0                       # inextensible inner layer
CHAMBERS = 8
CHAMBER_PITCH = 13.5
CHAMBER_GAP = 2.0
CHAMBER_H_ROOT, CHAMBER_H_TIP = 18.0, 12.0
WALL = 1.5
CLAMP_DEPTH = 28.0                   # clamp hangs this far under the palm
FINGER_Z0 = PALM_BOTTOM + CLAMP_DEPTH   # finger body starts here (local z = 0)

ALUMINIUM = Color(0.74, 0.76, 0.79)
ANODISED = Color(0.20, 0.22, 0.25)
SILICONE = Color(0.30, 0.62, 0.86)
FOAM = Color(0.16, 0.16, 0.17)
CABBAGE = Color(0.52, 0.72, 0.34)


def box(x0, x1, y0, y1, z0, z1):
    """Axis-aligned box from its extents."""
    return Pos(x0, y0, z0) * Box(x1 - x0, y1 - y0, z1 - z0, align=Align.MIN)


def cylinder(radius, z0, z1):
    align = (Align.CENTER, Align.CENTER, Align.MIN)
    return Pos(0, 0, z0) * Cylinder(radius, z1 - z0, align=align)


def radial_hole(radius, length, z, angle_deg, r0=0.0):
    """A cylinder along the radial direction at angle_deg, starting r0 from the axis."""
    hole = Pos(r0, 0, z) * Rot(0, 90, 0) * Cylinder(radius, length,
                                                    align=(Align.CENTER, Align.CENTER, Align.MIN))
    return Rot(0, 0, angle_deg) * hole


def flange_adapter():
    plate = cylinder(40.0, 0, ADAPTER_T) + cylinder(31.5 / 2, -5.0, 0)   # spigot into flange
    plate -= cylinder(WINDOW / 2 - 18, -5.0, ADAPTER_T)                   # cable bore
    for k in range(4):                                                    # M6 bolts, cbored
        a = math.radians(45 + 90 * k)
        x, y = 25 * math.cos(a), 25 * math.sin(a)
        plate -= Pos(x, y, 0) * cylinder(6.6 / 2, -5, ADAPTER_T)
        plate -= Pos(x, y, 0) * cylinder(11.0 / 2, ADAPTER_T - 6.5, ADAPTER_T)
    plate -= Pos(25, 0, 0) * cylinder(3.0, 0, 8)                          # 6 mm dowel
    for k in range(4):                                                    # M5 into the body
        a = math.radians(90 * k)
        plate -= Pos(34 * math.cos(a), 34 * math.sin(a), 0) * cylinder(5.5 / 2, 0, ADAPTER_T)
    return plate


def manifold_body():
    body = cylinder(50.0, BODY_TOP, PALM_TOP) - cylinder(WINDOW / 2, BODY_TOP, PALM_TOP)
    inlet_z = BODY_TOP + BODY_T / 2
    body += radial_hole(9.0, 12.0, inlet_z, 22.5, r0=46.0)               # G1/8 inlet boss
    body -= radial_hole(8.8 / 2, 30.0, inlet_z, 22.5, r0=40.0)           # tap drill
    body -= radial_hole(2.5, 12.0, inlet_z, 22.5, r0=WINDOW / 2 - 1)     # into the gallery
    for k in range(FINGERS):                                              # M5 outlets
        body -= radial_hole(4.2 / 2, 16.0, inlet_z, 90 * k + 45, r0=40.0)
    # ring gallery joining inlet and outlets
    gallery = cylinder(44.0, inlet_z - 3, inlet_z + 3) - cylinder(40.0, inlet_z - 3, inlet_z + 3)
    return body - gallery


def palm():
    plate = cylinder(52.0, PALM_TOP, PALM_BOTTOM)
    arm_reach = FINGER_INNER_RADIUS + 34
    for k in range(FINGERS):
        plate += Rot(0, 0, 90 * k) * box(0, arm_reach, -20, 20, PALM_TOP, PALM_BOTTOM)
    plate -= cylinder(WINDOW / 2, PALM_TOP, PALM_BOTTOM)
    for k in range(FINGERS):                                              # clamp bolts
        for dy in (-12, 12):
            plate -= Rot(0, 0, 90 * k) * Pos(FINGER_INNER_RADIUS + 12, dy, 0) * cylinder(
                2.25, PALM_TOP, PALM_BOTTOM)
    return plate


def palm_pad():
    ring = cylinder(58.0, PALM_BOTTOM, CABBAGE_TOP)
    return ring - cylinder(WINDOW / 2 + 3, PALM_BOTTOM, CABBAGE_TOP)


def fillet_outer(solid, radius, axis_along, group_axis, last=True):
    edges = solid.edges().filter_by(axis_along).group_by(group_axis)
    return solid.fillet(radius, edges[-1] if last else edges[0])


def finger_local():
    """One finger, root at local z = 0, inner face on x = 0, chambers toward +x."""
    w = FINGER_WIDTH / 2
    strain = box(0, STRAIN_T, -w, w, -2, FINGER_LENGTH - 8)
    root = box(0, 24, -14, 14, -16, 2)
    spine = box(STRAIN_T, STRAIN_T + 4.5, -w, w, 0, CHAMBERS * CHAMBER_PITCH + 2)
    tip = fillet_outer(box(-1.5, 8, -w, w, FINGER_LENGTH - 10, FINGER_LENGTH), 3.5,
                       Axis.Y, Axis.Z)
    finger = strain + root + spine + tip

    cavities = []
    for i in range(CHAMBERS):
        z0 = 2 + i * CHAMBER_PITCH
        z1 = z0 + CHAMBER_PITCH - CHAMBER_GAP
        h = CHAMBER_H_ROOT + (CHAMBER_H_TIP - CHAMBER_H_ROOT) * i / (CHAMBERS - 1)
        chamber = fillet_outer(box(STRAIN_T, STRAIN_T + h, -w, w, z0, z1), 3.0, Axis.Y, Axis.X)
        finger += chamber
        cavities.append(box(STRAIN_T + 0.75, STRAIN_T + h - WALL, -w + WALL, w - WALL,
                            z0 + WALL, z1 - WALL))
    for i in range(0, int(FINGER_LENGTH) - 16, 8):                   # grip ridges, inner face
        finger += box(-1.0, 0, -w, w, 4 + i, 6 + i)

    channel = box(STRAIN_T + 0.75, STRAIN_T + 2.75, -2, 2, -8, CHAMBERS * CHAMBER_PITCH - 1)
    inlet = Pos(STRAIN_T + 1.75, 0, -8) * Rot(0, 90, 0) * Cylinder(
        2.0, 24, align=(Align.CENTER, Align.CENTER, Align.MIN))
    for void in cavities + [channel, inlet]:
        finger -= void
    return finger


def clamp_local():
    clamp = box(-6, 30, -18, 18, -CLAMP_DEPTH, 2)
    clamp -= box(0, 24, -14, 14, -16, 2.01)                       # pocket for the root
    for dy in (-12, 12):                                          # M4 into the palm
        clamp -= Pos(12, dy, -CLAMP_DEPTH) * Cylinder(
            1.7, 10, align=(Align.CENTER, Align.CENTER, Align.MIN))
    clamp -= Pos(23.9, 0, -8) * Rot(0, 90, 0) * Cylinder(          # M5 push-in port
        4.2 / 2, 7, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return clamp


def place(local, k, tilt):
    """Move a finger-frame part to finger k: tilt about the root, then out to its arm."""
    return (Rot(0, 0, 90 * k) * Pos(FINGER_INNER_RADIUS, 0, FINGER_Z0)
            * Rot(0, tilt, 0) * local)


def reference_cabbage():
    """Make the cabbage head without its leaf relief, flat top against the palm pad."""
    pts = [(0, CABBAGE_HEIGHT)]                       # down the outline, top to base
    for i in range(9):
        a = math.pi / 2 * i / 8
        pts.append((CABBAGE_FLAT_RADIUS + (CABBAGE_RADIUS - CABBAGE_FLAT_RADIUS) * math.sin(a),
                    CABBAGE_BULGE_Z + (CABBAGE_HEIGHT - CABBAGE_BULGE_Z) * math.cos(a)))
    for i in range(1, 9):
        a = math.pi / 2 * i / 8
        pts.append((CABBAGE_BASE_RADIUS + (CABBAGE_RADIUS - CABBAGE_BASE_RADIUS) * math.cos(a),
                    CABBAGE_BULGE_Z * (1 - math.sin(a))))
    pts.append((0, 0))
    # cabbage z (up from its base) -> tool z (down from the flange)
    profile = make_face(Polyline(*[(r, 0, CABBAGE_TOP + CABBAGE_HEIGHT - z) for r, z in pts],
                                 close=True))
    return revolve(profile, Axis.Z)


def part(shape, label, color):
    solid = shape if isinstance(shape, (Solid, Compound)) else shape.solids()[0]
    solid.label = label
    solid.color = color
    return solid


def main():
    finger = finger_local()
    clamp = clamp_local()
    parts = [
        part(flange_adapter(), 'flange_adapter', ALUMINIUM),
        part(manifold_body(), 'manifold_body', ANODISED),
        part(palm(), 'palm', ALUMINIUM),
        part(palm_pad(), 'palm_pad_foam', FOAM),
    ]
    for k in range(FINGERS):
        parts.append(part(place(clamp, k, FINGER_OPEN_TILT), f'finger_clamp_{k + 1}', ANODISED))
        parts.append(part(place(finger, k, FINGER_OPEN_TILT), f'soft_finger_{k + 1}', SILICONE))

    gripper = Compound(children=parts, label='cabbage_soft_gripper')
    export_step(gripper, str(HERE / 'cabbage_soft_gripper.step'))

    cabbage = part(reference_cabbage(), 'reference_cabbage_head', CABBAGE)
    scene = Compound(children=[Compound(children=parts, label='cabbage_soft_gripper'), cabbage],
                     label='cabbage_soft_gripper_with_cabbage')
    export_step(scene, str(HERE / 'cabbage_soft_gripper_with_cabbage.step'))

    for p in parts + [cabbage]:
        bb = p.bounding_box()
        print(f'{p.label:24s} {p.volume / 1000:8.1f} cm3   z {bb.min.Z:6.1f} .. {bb.max.Z:6.1f}')
    return parts, cabbage


if __name__ == '__main__':
    main()
