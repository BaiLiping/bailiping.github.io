"""Measure the truck's upper silhouette against all 36 Ford studio frames.

From the repository root, pass one or more GLB paths to compare:
    python ford-f150-raptor-r/frame-by-frame/measure_outline.py before.glb after.glb
Requires Python 3, NumPy, Pillow (WebP support) and SciPy. A Draco-compressed
GLB also needs Node.js for the checked-in model/decode_model.cjs decoder.

For each fixed viewer camera, collect the topmost pixel in each column and
the two outermost pixels in each row. Omit the mast and clip both contours
above the wheels and ground shadow. Pool Euclidean nearest-neighbor distances
in both directions over all frames, in native 2160 × 926 pixels. Each distinct
contour pixel contributes once in its direction and frame. This measures the
upper exterior outline only. Camera alignment, reference year and foreground
threshold also affect the scores.
"""
import argparse
import csv
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from PIL import Image
from scipy.ndimage import binary_opening
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


PAGE = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 2160, 926
SKIP = tuple('RaptorR_' + part for part in (
    'RadioAntenna', 'Tire', 'Rim', 'Int_', 'DoorCard_', 'Eng_', 'Susp',
    'FOX', 'Chassis', 'Wheelhouse',
))


def read_glb(path):
    data = path.read_bytes()
    if data[:4] != b'glTF' or data[16:20] != b'JSON':
        raise ValueError(f'Expected a binary glTF file: {path}')
    end = 20 + struct.unpack_from('<I', data, 12)[0]
    doc = json.loads(data[20:end])
    if 'KHR_draco_mesh_compression' in doc.get('extensionsUsed', ()):
        with tempfile.TemporaryDirectory() as directory:
            decoded = Path(directory) / 'decoded.glb'
            subprocess.run(['node', PAGE / 'model/decode_model.cjs', path, decoded],
                           stdout=subprocess.DEVNULL, check=True)
            return read_glb(decoded)
    return doc, memoryview(data)[end + 8:]


def geometry(path):
    """Apply the assembled rig's glTF transforms and return unique triangle edges."""
    doc, binary = read_glb(path)
    vertices, triangles = [], []

    def array(index):
        acc = doc['accessors'][index]
        view = doc['bufferViews'][acc['bufferView']]
        dtype = np.dtype({5121: 'u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}[acc['componentType']])
        width = {'SCALAR': 1, 'VEC3': 3}[acc['type']]
        offset = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
        stride = view.get('byteStride', dtype.itemsize * width)
        return np.ndarray((acc['count'], width), dtype, binary, offset, (stride, dtype.itemsize))

    count = 0

    def visit(index, parent):
        nonlocal count
        node = doc['nodes'][index]
        local = np.eye(4)
        if 'matrix' in node:
            local = np.array(node['matrix']).reshape(4, 4).T
        else:
            if 'rotation' in node:
                local[:3, :3] = Rotation.from_quat(node['rotation']).as_matrix()
            local[:3, :3] *= node.get('scale', [1, 1, 1])
            local[:3, 3] = node.get('translation', [0, 0, 0])
        world = parent @ local
        for child in node.get('children', []):
            visit(child, world)
        if 'mesh' not in node or node.get('name', '').startswith(SKIP):
            return
        for part in doc['meshes'][node['mesh']]['primitives']:
            if part.get('mode', 4) != 4 or 'indices' not in part:
                raise ValueError('Expected indexed triangles from the truck exporter')
            xyz = array(part['attributes']['POSITION']) @ world[:3, :3].T + world[:3, 3]
            xyz = xyz[:, [0, 2, 1]] * [1, -1, 1]  # Y-up GLB to Z-up model coordinates
            if xyz[:, 2].max() < 0.82:
                continue
            faces = array(part['indices']).reshape(-1, 3).astype(np.int64)
            if faces.max() >= len(xyz):
                raise ValueError(f"Invalid triangle index in {node['name']}")
            triangles.append(faces + count)
            vertices.append(xyz)
            count += len(xyz)

    for root in doc['scenes'][doc.get('scene', 0)]['nodes']:
        visit(root, np.eye(4))

    # Pack unordered endpoint pairs into single integers for deduplication.
    faces = np.vstack(triangles)
    a, b = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    keys = np.unique(np.minimum(a, b) * count + np.maximum(a, b))
    return np.vstack(vertices), np.divmod(keys, count)


def project(pose, xyz):
    """Use the web viewer's target, azimuth, inclination, roll and vertical FOV."""
    theta, phi, roll = pose['theta'], pose['phi'], pose.get('roll', 0)
    center = np.asarray(pose['center'])[[0, 2, 1]] * [1, -1, 1]
    outward = np.array([np.cos(theta) * np.sin(phi), -np.sin(theta) * np.sin(phi), np.cos(phi)])
    right = np.array([np.sin(theta), np.cos(theta), 0])
    up = np.cross(outward, right)
    camera = (xyz - center) @ np.column_stack([right, -up, outward])
    focal = HEIGHT / 2 / np.tan(np.deg2rad(pose['fov']) / 2)
    xy = camera[:, :2] * focal / (pose['distance'] - camera[:, 2, None])
    c, s = np.cos(roll), np.sin(roll)
    return xy @ np.array([[c, s], [-s, c]]) + [WIDTH / 2, HEIGHT / 2]


def crossings(x, y, edges):
    """Sample edges at pixel centers, including the lower endpoint only."""
    a, b = edges
    first = np.ceil(x - 0.5).astype(np.int32)
    span = first[b] - first[a]
    active = span != 0
    reverse = span[active] < 0
    a, b = a[active], b[active]
    a, b = np.where(reverse, b, a), np.where(reverse, a, b)
    start = first[a]
    counts = first[b] - start
    slope = (y[b] - y[a]) / (x[b] - x[a])

    # Flatten variable-length runs of columns so each edge is evaluated at
    # every scanline it crosses, including long edges and nearly vertical ones.
    row = np.repeat(np.arange(len(a)), counts)
    offset = np.arange(len(row)) - (np.cumsum(counts) - counts)[row]
    column = start[row] + offset
    sample = y[a[row]] + slope[row] * (column + 0.5 - x[a[row]])
    return column, np.floor(sample).astype(np.int32)


def outline(top, left, right, cut):
    x = np.flatnonzero(top < cut)
    y = np.arange(cut)
    rows = y[(left[y] < WIDTH) & (right[y] >= 0)]
    points = np.vstack([np.column_stack([x, top[x]]),
                        np.column_stack([left[rows], rows]),
                        np.column_stack([right[rows], rows])])
    return np.unique(points, axis=0)


def model_outline(uv, edges, cut):
    if not np.all((uv >= 0) & (uv < [WIDTH, HEIGHT])):
        raise ValueError('The truck falls outside the viewer frame')
    top = np.full(WIDTH, HEIGHT, dtype=np.int32)
    left = np.full(HEIGHT, WIDTH, dtype=np.int32)
    right = np.full(HEIGHT, -1, dtype=np.int32)
    columns, y = crossings(uv[:, 0], uv[:, 1], edges)
    np.minimum.at(top, columns, y)
    rows, x = crossings(uv[:, 1], uv[:, 0], edges)
    np.minimum.at(left, rows, x)
    np.maximum.at(right, rows, x)
    return outline(top, left, right, cut)


def references():
    views = json.loads((PAGE / 'raptor-views.json').read_text())
    poses = json.loads((PAGE / 'exterior-photo-cameras.json').read_text())
    result = []
    for view in views:
        if not view['id'].startswith('view-') or not view.get('legacyId', '').startswith('ford-360-'):
            continue
        pose = poses[view['id']]
        # Exclude the tires even when a raised camera sees the far axle higher
        # in the frame than the vehicle center at 1.04 m.
        corners = [[x, y, 1.0] for x in (-2.32, 2.32) for y in (-1.12, 1.12)]
        cut = int(min(project(pose, [[0, 0, 1.04]])[0, 1], project(pose, corners)[:, 1].min()))
        with Image.open(PAGE / view['image']) as image:
            if image.size != (WIDTH, HEIGHT):
                raise ValueError(f"Unexpected reference size for {view['id']}")
            mask = np.asarray(image.convert('L')) < 205
        # The background is approximately 240. A 5-pixel horizontal opening
        # removes the thin fender mast without fitting a mask to the model.
        mask = binary_opening(mask, structure=np.ones((1, 5), bool))
        top = np.where(mask.any(axis=0), mask.argmax(axis=0), HEIGHT)
        left = np.where(mask.any(axis=1), mask.argmax(axis=1), WIDTH)
        right = np.where(mask.any(axis=1), WIDTH - 1 - mask[:, ::-1].argmax(axis=1), -1)
        result.append((view['id'], pose, cut, outline(top, left, right, cut)))
    if len(result) != 36:
        raise ValueError(f'Expected 36 Ford frames, found {len(result)}')
    return result


def measure(path, frames):
    vertices, edges = geometry(path)
    errors, rows = [], []
    for name, pose, cut, reference in frames:
        model = model_outline(project(pose, vertices), edges, cut)
        distances = np.concatenate([cKDTree(reference).query(model)[0],
                                    cKDTree(model).query(reference)[0]])
        errors.append(distances)
        rows.append([str(path), name, cut, len(distances), distances.mean(),
                     np.median(distances), np.percentile(distances, 95), distances.max()])
    values = np.concatenate(errors)
    print(f'{path} ({len(frames)} frames, {len(values)} samples) '
          f'mean {values.mean():.3f} px, median {np.median(values):.3f} px, '
          f'95th percentile {np.percentile(values, 95):.3f} px, maximum {values.max():.2f} px',
          flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description='Measure upper-body contour distances in the Ford viewer.')
    parser.add_argument('models', nargs='+', type=Path, help='assembled GLB path')
    parser.add_argument('--csv', type=Path, help='optional per-view output file')
    args = parser.parse_args()
    frames = references()
    rows = [row for path in args.models for row in measure(path, frames)]
    if args.csv:
        with args.csv.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['model', 'view', 'cutoff_y', 'samples', 'mean_px', 'median_px', 'p95_px', 'max_px'])
            writer.writerows(rows)


if __name__ == '__main__':
    main()
