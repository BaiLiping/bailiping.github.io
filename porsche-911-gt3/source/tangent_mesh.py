"""Supply a glTF tangent frame for new Draco-compressed, normal-mapped parts."""

import numpy as np
from mesh import Model, norm, draco


def tangent_frame(points, normals, triangles, uv):
    """Average each UV derivative over adjacent triangles by geometric area."""
    a, b, c = triangles.T
    edge1, edge2 = points[b] - points[a], points[c] - points[a]
    s, t = (uv[b] - uv[a]).T
    u, w = (uv[c] - uv[a]).T
    determinant = s * w - t * u
    area = np.linalg.norm(np.cross(edge1, edge2), axis=1)
    weight = np.divide(area, determinant, out=np.zeros_like(area), where=abs(determinant) > 1e-10)

    def accumulate(first, second):
        values = (first[:, None] * edge1 + second[:, None] * edge2) * weight[:, None]
        result = np.zeros_like(points, dtype=np.float64)
        for indices in (a, b, c):
            np.add.at(result, indices, values)
        return result

    tangent = accumulate(w, -t)
    bitangent = accumulate(-u, s)
    n = norm(normals)
    tangent -= n * np.sum(n * tangent, axis=1)[:, None]
    # The profile is mapped in projection on the tire shoulder. A narrow
    # edge perpendicular to the UV plane can have a singular derivative.
    lost = np.linalg.norm(tangent, axis=1) < 1.0e-8
    nearest_axis = np.eye(3)[np.argmin(abs(n[lost]), axis=1)]
    tangent[lost] = np.cross(n[lost], nearest_axis)
    tangent = norm(tangent)
    sign = np.where(np.sum(np.cross(n, tangent) * bitangent, axis=1) < 0, -1.0, 1.0)
    # Transform from X-forward / Z-up to glTF. The rotation keeps handedness.
    vector = tangent[:, [0, 2, 1]] * [1, 1, -1]
    return np.ascontiguousarray(np.column_stack([vector, sign]), dtype=np.float32)


class NormalMapModel(Model):
    """Use the shared batch writer's generic Draco channel for tangent.xyzw."""

    def pack(self, mat, batch):
        spec = self.restore.get((self.name, mat))
        if not spec or "uv" not in spec:
            return super().pack(mat, batch)
        ((v, n, f),) = batch
        spec["generic"] = {3: tangent_frame(v, n, f, spec["uv"])}
        part = super().pack(mat, batch)
        for attrs in [part["attributes"], part["extensions"][draco]["attributes"]]:
            attrs["TANGENT"] = attrs.pop("_STUDIO_VISIBILITY")
        self.g["accessors"][part["attributes"]["TANGENT"]]["type"] = "VEC4"
        return part
