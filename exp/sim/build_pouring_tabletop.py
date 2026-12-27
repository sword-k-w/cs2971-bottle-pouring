"""Build a tabletop USD asset for the X2Real pouring scene.

Run with an OpenUSD-enabled Python:
    python exp/sim/build_pouring_tabletop.py pouring_tabletop.usda
"""

import argparse
import math
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics


TABLE_HEIGHT = 0.75
TRAY_LENGTH = 0.40
TRAY_WIDTH = 0.25
TRAY_HEIGHT = 0.05
TRAY_THICKNESS = 0.003
BOTTLE_DIAMETER = 0.065
BOTTLE_HEIGHT = 0.125
BOTTLE_CAP_DIAMETER = 0.045
BOTTLE_CAP_HEIGHT = 0.025  # Included in the measured total.
CYLINDER_DIAMETER = 0.025
CYLINDER_HEIGHT = 0.18
CYLINDER_PROXY_THICKNESS = 0.0005
WALL_CLEARANCE = 1.20
WALL_HEIGHT = 2.50
WALL_THICKNESS = 0.10
WHITE = (0.88, 0.88, 0.85)


def translated_xform(stage, path, position):
    xform = UsdGeom.Xform.Define(stage, path)
    xform.AddTranslateOp().Set(Gf.Vec3d(*position))
    return xform


def box(stage, path, center, size, *, yaw=0.0, color=WHITE, opacity=1.0):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    if yaw:
        cube.AddRotateZOp().Set(yaw)
    cube.AddScaleOp().Set(Gf.Vec3d(*size))
    cube.CreateDisplayColorAttr([color])
    cube.CreateDisplayOpacityAttr([opacity])
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def room_walls(stage, path, table_length, table_width):
    inner_length = table_length + 2 * WALL_CLEARANCE
    inner_width = table_width + 2 * WALL_CLEARANCE
    z = WALL_HEIGHT / 2
    color = (0.74, 0.77, 0.80)
    box(stage, f"{path}/LeftWall", (-(inner_length + WALL_THICKNESS) / 2, 0, z),
        (WALL_THICKNESS, inner_width, WALL_HEIGHT), color=color)
    # Extend the front wall through the thickness of the left wall to close the corner.
    box(stage, f"{path}/FrontWall", (-WALL_THICKNESS / 2, -(inner_width + WALL_THICKNESS) / 2, z),
        (inner_length + WALL_THICKNESS, WALL_THICKNESS, WALL_HEIGHT), color=color)


def tray(stage, path, x, y, yaw_degrees=0):
    xform = translated_xform(stage, path, (x, y, TABLE_HEIGHT))
    xform.AddRotateZOp().Set(yaw_degrees)
    length, width = TRAY_LENGTH, TRAY_WIDTH
    thickness = TRAY_THICKNESS
    wall_height = TRAY_HEIGHT - thickness
    wall_z = thickness + wall_height / 2
    box(stage, f"{path}/Floor", (0, 0, thickness / 2), (length, width, thickness))
    for sign, end in ((-1, "Negative"), (1, "Positive")):
        box(
            stage, f"{path}/End{end}",
            (sign * (length - thickness) / 2, 0, wall_z),
            (thickness, width, wall_height),
        )
        box(
            stage, f"{path}/Side{end}",
            (0, sign * (width - thickness) / 2, wall_z),
            (length - 2 * thickness, thickness, wall_height),
        )


def cylinder(stage, path, diameter, height, base_z, color, opacity=1.0):
    shape = UsdGeom.Cylinder.Define(stage, path)
    shape.CreateAxisAttr(UsdGeom.Tokens.z)
    shape.CreateRadiusAttr(diameter / 2)
    shape.CreateHeightAttr(height)
    shape.AddTranslateOp().Set(Gf.Vec3d(0, 0, base_z + height / 2))
    shape.CreateDisplayColorAttr([color])
    shape.CreateDisplayOpacityAttr([opacity])
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())


def measuring_cylinder(stage, path):
    translated_xform(stage, path, (0, 0, TRAY_THICKNESS))
    color = (0.52, 0.78, 0.88)
    thickness = CYLINDER_PROXY_THICKNESS
    cylinder(stage, f"{path}/Base", CYLINDER_DIAMETER, thickness, 0, color, .5)
    segments = 24
    half_angle = math.pi / segments
    outer_radius = CYLINDER_DIAMETER / 2 * math.cos(half_angle)
    radius = outer_radius - thickness / 2
    width = 2 * outer_radius * math.tan(half_angle)
    for index in range(segments):
        angle = 2 * half_angle * (index + .5)
        box(stage, f"{path}/Wall_{index:02d}",
            (radius * math.cos(angle), radius * math.sin(angle), CYLINDER_HEIGHT / 2),
            (thickness, width, CYLINDER_HEIGHT),
            yaw=math.degrees(angle), color=color, opacity=.28)
    translated_xform(stage, f"{path}/Opening", (0, 0, CYLINDER_HEIGHT))


def bottle(stage, path, x, y, color):
    root = translated_xform(stage, path, (x, y, TRAY_THICKNESS))
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    # Provisional filled mass. Replace with a measured value before tuning grasps.
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(0.25)
    body_height = BOTTLE_HEIGHT - BOTTLE_CAP_HEIGHT
    cylinder(stage, f"{path}/Body", BOTTLE_DIAMETER, body_height, 0, color)
    cylinder(stage, f"{path}/Cap", BOTTLE_CAP_DIAMETER, BOTTLE_CAP_HEIGHT, body_height, color)
    translated_xform(stage, f"{path}/Mouth", (0, 0, BOTTLE_HEIGHT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output .usda file")
    parser.add_argument("--table-length", type=float, default=1.20, help="Meters")
    parser.add_argument("--table-width", type=float, default=0.65, help="Meters")
    parser.add_argument("--tray-a-left-gap", type=float, default=0.20,
                        help="Gap in meters between tray A and the table's left short edge")
    parser.add_argument("--tray-spacing", type=float, default=0.595,
                        help="Distance in meters between tray centers along the table length")
    parser.add_argument("--tray-b-front-gap", type=float, default=0.05,
                        help="Gap in meters between tray B and the table's front long edge")
    args = parser.parse_args()
    if args.output.suffix != ".usda":
        parser.error("output must end in .usda")
    tray_a_x = -args.table_length / 2 + args.tray_a_left_gap + TRAY_WIDTH / 2
    tray_b_x = tray_a_x + args.tray_spacing
    dimensions = (args.table_length, args.table_width, args.tray_spacing, args.tray_a_left_gap)
    if not all(math.isfinite(value) for value in dimensions) or (
        args.tray_a_left_gap < 0
        or args.tray_spacing < (TRAY_LENGTH + TRAY_WIDTH) / 2
        or tray_b_x + TRAY_LENGTH / 2 > args.table_length / 2
        or args.table_width < TRAY_LENGTH
    ):
        parser.error("both trays must fit on the table without overlapping")
    if not 0 <= args.tray_b_front_gap <= args.table_width - TRAY_WIDTH:
        parser.error("tray B front gap must keep the tray inside the table edges")
    if args.output.exists() or args.output.is_symlink():
        parser.error("choose a new output file")

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/PouringTabletop")
    stage.SetDefaultPrim(root.GetPrim())
    base = "/PouringTabletop"
    box(stage, f"{base}/Table", (0, 0, TABLE_HEIGHT / 2),
        (args.table_length, args.table_width, TABLE_HEIGHT))
    room_walls(stage, base, args.table_length, args.table_width)
    tray_a = f"{base}/TrayA"
    tray(stage, tray_a, tray_a_x, 0, yaw_degrees=-90)
    tray_b_y = (TRAY_WIDTH - args.table_width) / 2 + args.tray_b_front_gap
    tray(stage, f"{base}/TrayB", tray_b_x, tray_b_y)
    measuring_cylinder(stage, f"{base}/TrayB/MeasuringCylinder")
    for name, x, y, color in (
        ("Green", -0.09, 0.06, (0.06, 0.42, 0.27)),
        ("Blue", -0.09, -0.06, (0.08, 0.23, 0.77)),
        ("Yellow", 0.09, 0.06, (0.9, 0.74, 0.06)),
        ("Red", 0.09, -0.06, (0.8, 0.12, 0.12)),
    ):
        bottle(stage, f"{tray_a}/{name}Bottle", x, y, color)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(stage.GetRootLayer().ExportToString())


if __name__ == "__main__":
    main()
