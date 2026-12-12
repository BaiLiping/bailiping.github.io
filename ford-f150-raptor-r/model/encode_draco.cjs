/**
 * Compress the rigid, indexed Blender export with draco3d alone.
 * NODE_PATH=/path/to/node_modules node encode_draco.cjs rebuilt.glb truck.glb
 * Keep the scene graph, extras, material extensions and image bytes intact.
 */
const fs = require('node:fs');
const assert = require('node:assert/strict');
const draco = require('draco3d');
const extension = 'KHR_draco_mesh_compression';
const [src, dest] = process.argv.slice(2);
if (!src || !dest) throw Error('Usage: node encode_draco.cjs input.glb output.glb');

const bytes = fs.readFileSync(src);
assert.equal(bytes.toString('ascii', 0, 4), 'glTF');
assert.equal(bytes.readUInt32LE(4), 2);
const jsonEnd = 20 + bytes.readUInt32LE(12);
const doc = JSON.parse(bytes.subarray(20, jsonEnd));
const bin = bytes.subarray(jsonEnd + 8);
assert(doc.buffers.length === 1 && !doc.buffers[0].uri && !doc.animations?.length &&
  !doc.skins?.length && !doc.extensionsUsed?.includes(extension), 'Expected a rigid uncompressed GLB');
const {bufferViews, accessors} = doc;
const types = {5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array,
  5125: Uint32Array, 5126: Float32Array};
const dimensions = {SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4};

function values(acc) {
  const view = bufferViews[acc.bufferView];
  const Type = types[acc.componentType], n = dimensions[acc.type];
  assert(view && Type && n && !acc.sparse, 'Expected a dense scalar or vector accessor');
  const start = bin.byteOffset + (view.byteOffset || 0) + (acc.byteOffset || 0);
  const stride = view.byteStride || n * Type.BYTES_PER_ELEMENT;
  if (stride === n * Type.BYTES_PER_ELEMENT) return new Type(bin.buffer, start, n * acc.count);
  const data = new Type(n * acc.count);
  for (let i = 0; i < acc.count; i++) data.set(new Type(bin.buffer, start + i * stride, n), i * n);
  return data;
}

const chunks = [];
let offset = 0;
doc.bufferViews = [];
doc.accessors = [];
function append(data) {
  const index = doc.bufferViews.push({buffer: 0, byteOffset: offset, byteLength: data.length}) - 1;
  const pad = Buffer.alloc((-data.length) & 3);
  chunks.push(data, pad);
  offset += data.length + pad.length;
  return index;
}

// A Draco stream can split vertices at seams and reorder points. Each primitive
// gets its own accessor metadata even if Blender shared the source accessor.
function descriptor({bufferView, byteOffset, ...meta}, count) {
  return doc.accessors.push({...meta, count}) - 1;
}

function compress(d, p) {
  assert((p.mode ?? 4) === 4 && p.indices != null && !p.targets, 'Expected indexed triangles');
  const builder = new d.MeshBuilder(), mesh = new d.Mesh();
  const encoder = new d.Encoder(), data = new d.DracoInt8Array();
  try {
    const indices = accessors[p.indices], positions = accessors[p.attributes.POSITION];
    const faces = indices.count / 3;
    assert(Number.isInteger(faces));
    builder.AddFacesToMesh(mesh, faces, new Uint32Array(values(indices)));
    const attributes = {};
    for (const [name, id] of Object.entries(p.attributes)) {
      const acc = accessors[id];
      assert.equal(acc.count, positions.count);
      const kind = name === 'POSITION' ? d.POSITION : name === 'NORMAL' ? d.NORMAL :
        name.startsWith('TEXCOORD_') ? d.TEX_COORD : name.startsWith('COLOR_') ? d.COLOR : d.GENERIC;
      const add = {5120: 'AddInt8Attribute', 5121: 'AddUInt8Attribute', 5122: 'AddInt16Attribute',
        5123: 'AddUInt16Attribute', 5125: 'AddUInt32Attribute', 5126: 'AddFloatAttribute'}[acc.componentType];
      const uniqueId = builder[add](mesh, kind, acc.count, dimensions[acc.type], values(acc));
      assert(uniqueId >= 0);
      if (acc.normalized) builder.SetNormalizedFlagForAttribute(mesh, uniqueId, true);
      attributes[name] = uniqueId;
    }
    encoder.SetTrackEncodedProperties(true);
    encoder.SetSpeedOptions(5, 5);
    encoder.SetEncodingMethod(d.MESH_EDGEBREAKER_ENCODING);
    for (const [type, bits] of [[d.POSITION, 16], [d.NORMAL, 12], [d.TEX_COORD, 14],
      [d.GENERIC, 12], [d.COLOR, 12]]) encoder.SetAttributeQuantization(type, bits);
    let size = encoder.EncodeMeshToDracoBuffer(mesh, data);
    if (size <= 0 || encoder.GetNumberOfEncodedFaces() !== faces) {
      // Preserve even degenerate triangles in imported parts.
      encoder.SetEncodingMethod(d.MESH_SEQUENTIAL_ENCODING);
      size = encoder.EncodeMeshToDracoBuffer(mesh, data);
    }
    assert(size > 0 && encoder.GetNumberOfEncodedFaces() === faces, 'Draco failed to encode triangles');
    const count = encoder.GetNumberOfEncodedPoints();
    assert(count > 0);
    const stream = Buffer.alloc(size);
    for (let i = 0; i < size; i++) stream[i] = data.GetValue(i);
    p.extensions ??= {};
    p.extensions[extension] = {bufferView: append(stream), attributes};
    p.indices = doc.accessors.push({type: 'SCALAR', count: indices.count,
      componentType: count <= 65535 ? 5123 : 5125}) - 1;
    for (const [name, id] of Object.entries(p.attributes)) p.attributes[name] = descriptor(accessors[id], count);
  } finally {
    for (const obj of [data, encoder, mesh, builder]) d.destroy(obj);
  }
}

async function main() {
  const d = await draco.createEncoderModule();
  for (const image of doc.images || []) {
    if (image.bufferView == null) continue;
    const {byteOffset = 0, byteLength} = bufferViews[image.bufferView];
    image.bufferView = append(bin.subarray(byteOffset, byteOffset + byteLength));
  }
  for (const mesh of doc.meshes) for (const p of mesh.primitives) compress(d, p);
  (doc.extensionsUsed ??= []).push(extension);
  (doc.extensionsRequired ??= []).push(extension);
  doc.buffers[0].byteLength = offset;
  const json = Buffer.from(JSON.stringify(doc));
  const pad = Buffer.alloc((-json.length) & 3, 0x20);
  const header = Buffer.alloc(20), binary = Buffer.alloc(8);
  header.write('glTF');
  header.writeUInt32LE(2, 4);
  header.writeUInt32LE(28 + json.length + pad.length + offset, 8);
  header.writeUInt32LE(json.length + pad.length, 12);
  header.write('JSON', 16);
  binary.writeUInt32LE(offset);
  binary.write('BIN\0', 4);
  fs.writeFileSync(dest, Buffer.concat([header, json, pad, binary, ...chunks]));
  console.log(`Encoded ${doc.meshes.length} meshes in ${fs.statSync(dest).size} bytes`);
}
main().catch(error => { console.error(error); process.exitCode = 1; });
