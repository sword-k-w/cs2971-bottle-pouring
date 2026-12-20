"""Export EX001 joint anchors and collision vertices for a CPU grasp check."""
import json
import sys

from pxr import Gf, Usd, UsdGeom, UsdPhysics


def quaternion(value):
    return [value.GetReal(), *value.GetImaginary()]


robot = Usd.Stage.Open(sys.argv[1])
cache = UsdGeom.XformCache()
joints = []
colliders = []
for prim in robot.Traverse():
    if prim.IsA(UsdPhysics.Joint):
        joint = UsdPhysics.Joint(prim)
        parent = joint.GetBody0Rel().GetTargets()[0]
        child = joint.GetBody1Rel().GetTargets()[0]
        joints.append({
            "name": prim.GetName(), "parent": parent.name, "child": child.name,
            "type": prim.GetTypeName(),
            "p0": list(joint.GetLocalPos0Attr().Get()),
            "p1": list(joint.GetLocalPos1Attr().Get()),
            "r0": quaternion(joint.GetLocalRot0Attr().Get()),
            "r1": quaternion(joint.GetLocalRot1Attr().Get()),
            "axis": prim.GetAttribute("physics:axis").Get(),
            "low": prim.GetAttribute("physics:lowerLimit").Get(),
            "high": prim.GetAttribute("physics:upperLimit").Get(),
        })
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        link = prim.GetParent()
        while not link.HasAPI(UsdPhysics.RigidBodyAPI):
            link = link.GetParent()
        to_link = cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(link).GetInverse()
        mesh = UsdGeom.Mesh(prim)
        if mesh:
            points = [list(to_link.Transform(point)) for point in mesh.GetPointsAttr().Get()]
            colliders.append({
                "link": link.GetName(), "points": points,
                "faceVertexCounts": list(mesh.GetFaceVertexCountsAttr().Get()),
                "faceVertexIndices": list(mesh.GetFaceVertexIndicesAttr().Get()),
                "approximation": prim.GetAttribute("physics:approximation").Get(),
            })
        else:
            cylinder = UsdGeom.Cylinder(prim)
            axes = [Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1)]
            axis_index = "XYZ".index(cylinder.GetAxisAttr().Get())
            vectors = [to_link.TransformDir(axis) for axis in axes]
            axial = vectors[axis_index]
            radial_scale = max(vector.GetLength() for i, vector in enumerate(vectors) if i != axis_index)
            rotation = Gf.Rotation(axes[2], axial.GetNormalized()).GetQuat()
            colliders.append({
                "link": link.GetName(), "position": list(to_link.ExtractTranslation()),
                "rotation": quaternion(rotation),
                "size": [cylinder.GetRadiusAttr().Get() * radial_scale,
                         cylinder.GetHeightAttr().Get() * axial.GetLength() / 2],
            })

table = Usd.Stage.Open(sys.argv[2])
bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
objects = []
for prim in table.Traverse():
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        box = bounds.ComputeWorldBound(prim).ComputeAlignedRange()
        cylinder = prim.IsA(UsdGeom.Cylinder)
        parent = prim.GetParent()
        is_bottle = cylinder and parent.HasAPI(UsdPhysics.RigidBodyAPI)
        name = str(prim.GetPath()).replace("/", "_")
        if is_bottle:
            name = parent.GetName()
            if prim.GetName() != "Body":
                name += f"_{prim.GetName()}"
        shape = {
            "name": name,
            "position": list(box.GetMidpoint()), "size": list(box.GetSize()), "cylinder": cylinder,
        }
        if is_bottle and prim.GetName() != "Body":
            shape["bottle"] = parent.GetName()
        if prim.IsA(UsdGeom.Cube):
            matrix = cache.GetLocalToWorldTransform(prim)
            side = UsdGeom.Cube(prim).GetSizeAttr().Get()
            shape["size"] = [
                side * matrix.TransformDir(axis).GetLength()
                for axis in (Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1))
            ]
            shape["rotation"] = quaternion(matrix.RemoveScaleShear().ExtractRotationQuat())
        appearance = UsdGeom.Gprim(prim)
        color = appearance.GetDisplayColorAttr().Get()
        opacity = appearance.GetDisplayOpacityAttr().Get()
        if color:
            shape["rgba"] = [*color[0], opacity[0] if opacity else 1.0]
        objects.append(shape)
print(json.dumps({"joints": joints, "colliders": colliders, "objects": objects}))
