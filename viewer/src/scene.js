// The picture: hands surfaces, colours and light to the graphics card, and turns places in the
// scene into places on the map and back.

import {
  BackSide, BufferAttribute, BufferGeometry, DataTexture, DataUtils, DoubleSide, FloatType, GLSL3,
  HalfFloatType, LinearFilter, LinearMipmapLinearFilter, Matrix4, Mesh, NoColorSpace,
  PerspectiveCamera, RawShaderMaterial, RedFormat, RedIntegerFormat, RGBAFormat, RGFormat,
  Scene as Group, Sphere, SRGBColorSpace, Texture, UnsignedByteType, UnsignedShortType, Vector2,
  Vector3, Vector4, WebGLRenderer, WebGLRenderTarget,
} from "three";
import { colourTable, ROWS, toLinear } from "./colours.js";
import { facing, outward, shadowCeiling, sunVector } from "./light.js";
import { BACKDROP, FLOOR, SKY, TOPS, WALLS, WATER, WATER_EDGE } from "./shaders.js";
import { Surface, sharpened, tilesOf } from "./surface.js";

const MODES = ["photo", "height", "slope", "difference", "uncertainty"];
const KEPT = 2; // surfaces in memory: enough to flick between two maps

const linear = (hex) => new Vector3(...[1, 3, 5]
  .map((i) => toLinear(parseInt(hex.slice(i, i + 2), 16) / 255)));
const plain = (hex) => new Vector3(...[1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255));

export class View {
  // `map` describes the data: shape, pixel, lift, floor, jump, layers, ranges. See main.js.
  constructor(canvas, context, photo, map, mostTiles) {
    this.map = map;
    this.canvas = canvas;
    const [rows, columns] = map.shape;
    this.factor = Math.max(1, Math.ceil(Math.max(rows, columns) / mostTiles));
    const steps = (count, metres) => Float64Array.from(
      { length: Math.ceil(count / this.factor) + 1 },
      (_, i) => Math.min(i * this.factor, count) * metres);
    this.edges = { down: steps(rows, map.pixel[0]), across: steps(columns, map.pixel[1]) };
    this.size = { x: columns * map.pixel[1], z: rows * map.pixel[0] };
    this.diagonal = Math.hypot(this.size.x, this.size.z);
    this.exaggeration = 1;
    this.growth = 1;
    this.lower = 0;
    this.flood = null;
    this.waterLevel = map.floor;
    this.degrees = 315;
    this.kept = new Map();

    this.renderer = new WebGLRenderer({ canvas, context, antialias: true });
    this.camera = new PerspectiveCamera(50, 1, 1, 1000);
    this.group = new Group();
    this.pieces = [];
    this.makeMaterials(photo);
    canvas.addEventListener("webglcontextrestored", () => this.drawAgain());
  }

  get raise() {
    return this.map.lift * this.exaggeration * Math.max(this.growth, 1e-4);
  }

  makeMaterials(photo) {
    const { renderer, map } = this;
    const picture = new Texture(photo);
    Object.assign(picture, { flipY: false, colorSpace: SRGBColorSpace, magFilter: LinearFilter,
      minFilter: LinearMipmapLinearFilter, needsUpdate: true,
      anisotropy: Math.min(8, renderer.capabilities.getMaxAnisotropy()) });
    const table = new DataTexture(colourTable(), 256, ROWS.length, RGBAFormat,
      UnsignedByteType);
    Object.assign(table, { colorSpace: SRGBColorSpace, needsUpdate: true });
    const photoPixel = this.size.x / photo.naturalWidth;
    // One set of values for all materials: a change here is seen by every one of them.
    this.values = {
      uTile: { value: new Vector2(this.edges.across[1], this.edges.down[1]) },
      uSize: { value: new Vector2(this.size.x, this.size.z) },
      uFloor: { value: map.floor },
      uRaise: { value: 1 },
      uLift: { value: map.lift },
      uEye: { value: new Vector3() },
      uSun: { value: new Vector3(...sunVector(this.degrees)) },
      uShading: { value: 1 },
      uMode: { value: 0 },
      uRange: { value: new Vector2(...map.ranges.height) },
      uPhoto: { value: picture },
      uTable: { value: table },
      uSky: { value: null },
      uCeiling: { value: null },
      uFacing: { value: null },
      uOutward: { value: null },
      uValues: { value: null },
      uHeights: { value: null },
      uLine: { value: new Vector4() },
      uHasLine: { value: 0 },
      uPick: { value: new Vector4(1, 1, 0, 0).multiplyScalar(1e6) },
      uMark: { value: linear("#d6127d") },
      uHaze: { value: new Vector3() },
      uFar: { value: 3 * this.diagonal },
      uWall: { value: linear("#c9c4ba") },
      uCutColour: { value: linear("#8d99a0") },
      uBlur: { value: Math.max(2, Math.log2(3 * this.edges.across[1] / photoPixel)) },
      uFromScreen: { value: new Matrix4() },
      uHigh: { value: new Vector3() },
      uHorizon: { value: new Vector3() },
      uLow: { value: new Vector3() },
      uWater: { value: linear("#1598d4") },
      uLevel: { value: map.floor },
      uLimit: { value: 0 },
      uPass: { value: null },
      uDoubt: { value: null },
      uPlaces: { value: null },
      uPlacesScale: { value: new Vector2(1, 1) },
      uHasPlaces: { value: 0 },
      uPlace: { value: linear("#0f9d63") },
    };
    const material = ({ vertex, fragment }, more = {}) => new RawShaderMaterial({
      glslVersion: GLSL3, vertexShader: vertex, fragmentShader: fragment, uniforms: this.values,
      ...more });
    this.tops = material(TOPS);
    this.walls = material(WALLS);
    const behind = { side: DoubleSide, depthTest: false, depthWrite: false };

    const whole = (paint) => {
      const geometry = new BufferGeometry();
      geometry.setDrawRange(0, 3);
      const mesh = new Mesh(geometry, paint);
      mesh.frustumCulled = false;
      return mesh;
    };
    const backdrop = whole(material(BACKDROP, behind));
    backdrop.renderOrder = -1;
    this.skyScene = new Group();
    this.skyScene.add(whole(material(SKY, behind)));

    const floor = new BufferGeometry();
    const [r, c] = [this.edges.down.length - 1, this.edges.across.length - 1];
    floor.setAttribute("cell", new BufferAttribute(new Uint16Array([0, 0, c, 0, 0, r, c, r]), 2));
    floor.setIndex([0, 2, 1, 1, 2, 3]);
    const plate = new Mesh(floor, material(FLOOR));
    plate.frustumCulled = false;
    this.group.add(backdrop, plate);

    const clear = { transparent: true, depthWrite: false };
    this.water = new Mesh(floor, material(WATER, { ...clear, side: DoubleSide }));
    // Turned over, as the water goes up from the edge where the wall below goes down.
    this.waterEdge = new Mesh(new BufferGeometry(), material(WATER_EDGE,
      { ...clear, side: BackSide }));
    for (const mesh of [this.water, this.waterEdge]) {
      mesh.frustumCulled = mesh.visible = false;
      this.group.add(mesh);
    }
  }

  // Shows one of the maps. Building takes a moment the first time.
  show(name, sharp) {
    const key = `${name} ${sharp}`;
    if (this.key === key) return;
    let entry = this.kept.get(key);
    if (!entry) {
      entry = this.build(this.map.layers.find((layer) => layer.name === name), sharp);
    }
    this.kept.delete(key);
    this.kept.set(key, entry); // the last one used stands at the end
    this.group.remove(...this.pieces.map((piece) => piece.mesh));
    Object.assign(this, { key, name, entry, surface: entry.surface, pieces: entry.pieces });
    this.group.add(...this.pieces.map((piece) => piece.mesh));
    this.values.uFacing.value = entry.facing;
    this.values.uOutward.value = entry.outward;
    this.values.uSky.value = entry.sky.texture;
    this.values.uCeiling.value = entry.ceiling;
    this.colourBy(MODES[this.values.uMode.value]);
    this.relight();
    for (const [old, unused] of this.kept) {
      if (this.kept.size <= KEPT) break;
      if (unused === entry) continue;
      for (const part of ["sky", "facing", "outward", "ceiling", "heights", "values"]) {
        unused[part]?.dispose();
      }
      for (const { mesh } of unused.pieces) mesh.geometry.dispose();
      unused.cut.dispose();
      this.kept.delete(old);
    }
  }

  build(layer, sharp) {
    const { map, edges } = this;
    const given = tilesOf(layer, this.factor);
    // Without a scale, an edge is as wide as in a photo of about 250 m.
    const options = map.known ? {} : { steep: 0.8 / map.lift, reach: Math.max(...map.shape) / 95 };
    const tiles = sharp ? sharpened(given, edges.down[1], edges.across[1], options) : given;
    const surface = new Surface(tiles, edges, map.jump(this.edges), map.floor);
    const { rows, columns } = tiles;

    const share = (data, size) => new BufferAttribute(data, size);
    const tops = { cell: share(surface.cells, 2), level: share(surface.levels, 1) };
    const walls = { place: share(surface.wallPlaces, 4), kind: share(surface.wallKinds, 4) };
    const pieces = [];
    for (const piece of surface.pieces) {
      for (const [parts, faces, first, count, paint] of [
        [tops, surface.faces, piece.first, piece.count, this.tops],
        [walls, surface.wallFaces, piece.firstWall, piece.wallCount, this.walls]]) {
        if (!count) continue;
        const geometry = new BufferGeometry();
        for (const [name, data] of Object.entries(parts)) geometry.setAttribute(name, data);
        geometry.setIndex(share(faces.subarray(first, first + count), 1));
        geometry.boundingSphere = new Sphere();
        const mesh = new Mesh(geometry, paint);
        mesh.matrixAutoUpdate = false;
        pieces.push({ mesh, piece });
      }
    }

    // The walls at the end of the data once more, for water that stands above them.
    const cut = new BufferGeometry();
    for (const [name, data] of Object.entries(walls)) cut.setAttribute(name, data);
    cut.setIndex(share(surface.wallFaces.filter((corner) => surface.wallKinds[4 * corner + 1]), 1));

    const texture = (data, format, type, smooth) => {
      const result = new DataTexture(data, columns, rows, format, type);
      if (smooth) result.minFilter = result.magFilter = LinearFilter;
      result.colorSpace = NoColorSpace;
      result.needsUpdate = true;
      return result;
    };
    const small = (values) => {
      const result = new Uint16Array(values.length);
      for (let i = 0; i < result.length; i++) {
        result[i] = DataUtils.toHalfFloat(Math.max(-1000, Math.min(1000, values[i])));
      }
      return texture(result, RGFormat, HalfFloatType, true);
    };
    const levels = Float32Array.from(tiles.heights, (v) => (v === v ? v : map.floor));
    const entry = { layer, tiles, surface, pieces, cut,
      heights: texture(levels, RedFormat, FloatType),
      ceiling: texture(new Float32Array(rows * columns), RedFormat, FloatType),
      facing: small(facing(surface)),
      outward: small(outward(tiles, edges.down[1], edges.across[1])),
      sky: new WebGLRenderTarget(columns, rows, { format: RedFormat, type: UnsignedByteType,
        minFilter: LinearFilter, magFilter: LinearFilter, depthBuffer: false }) };
    this.drawSky(entry);
    return entry;
  }

  drawSky(entry) {
    this.values.uHeights.value = entry.heights;
    this.renderer.setRenderTarget(entry.sky);
    this.renderer.render(this.skyScene, this.camera);
    this.renderer.setRenderTarget(null);
  }

  // After the graphics card was lost and came back, only what was drawn on it has to be redone.
  drawAgain() {
    for (const entry of this.kept.values()) this.drawSky(entry);
    this.render();
  }

  // Heights, slopes and differences of the full map, as places on their colour scales.
  scaleValues(entry) {
    const { map, factor } = this;
    const { rows, columns } = entry.tiles;
    const reference = map.layers.find((layer) => layer.name === "Reference");
    const estimate = map.layers[0];
    const [low, high] = map.ranges.height;
    const byte = (t) => 255 * Math.min(1, Math.max(0, t));
    const data = new Uint8Array(rows * columns * 4);
    for (let r = 0, i = 0; r < rows; r++) {
      const row = Math.min(map.shape[0] - 1, r * factor + (factor >> 1));
      for (let c = 0; c < columns; c++, i += 4) {
        const column = Math.min(map.shape[1] - 1, c * factor + (factor >> 1));
        data[i] = byte((entry.layer.at(row, column) - low) / (high - low));
        data[i + 1] = byte(map.slopeShare(entry.layer.steepness(row, column, ...map.pixel)));
        if (!reference) continue;
        const difference = estimate.at(row, column) - reference.at(row, column);
        if (Number.isNaN(difference)) continue;
        data[i + 2] = byte(0.5 + difference / (2 * map.ranges.difference));
        data[i + 3] = 255;
      }
    }
    const texture = new DataTexture(data, columns, rows, RGBAFormat, UnsignedByteType);
    texture.minFilter = texture.magFilter = LinearFilter;
    texture.needsUpdate = true;
    return texture;
  }

  // How wrong the estimate probably is. The same for all layers, so it is made only once.
  doubtValues() {
    const { map, factor } = this;
    const { rows, columns } = this.entry.tiles;
    const data = new Uint8Array(rows * columns * 2);
    for (let r = 0, i = 0; r < rows; r++) {
      const row = Math.min(map.shape[0] - 1, r * factor + (factor >> 1));
      for (let c = 0; c < columns; c++, i += 2) {
        const doubt = map.spread.at(row, Math.min(map.shape[1] - 1, c * factor + (factor >> 1)));
        if (Number.isNaN(doubt)) continue;
        data[i] = 255 * Math.min(1, Math.max(0, doubt / map.ranges.uncertainty));
        data[i + 1] = 255;
      }
    }
    const texture = new DataTexture(data, columns, rows, RGFormat, UnsignedByteType);
    texture.minFilter = texture.magFilter = LinearFilter;
    texture.unpackAlignment = 1; // two bytes per tile: a row need not end on a multiple of four
    texture.needsUpdate = true;
    return texture;
  }

  colourBy(mode) {
    this.values.uMode.value = MODES.indexOf(mode);
    if (mode === "uncertainty") this.values.uDoubt.value ??= this.doubtValues();
    if (mode !== "photo") this.entry.values ??= this.scaleValues(this.entry);
    this.values.uValues.value = this.entry.values ?? null;
  }

  // Everything that follows from the height scale or the sun.
  relight() {
    const { values, entry, edges, map } = this;
    values.uSun.value.set(...sunVector(this.degrees));
    const full = map.lift * this.exaggeration;
    entry.ceiling.image.data.set(shadowCeiling(entry.tiles, edges.down[1], edges.across[1],
      this.degrees, full, map.floor));
    entry.ceiling.needsUpdate = true;
    this.fitHeights();
  }

  fitHeights() {
    this.values.uRaise.value = this.raise;
    this.values.uShading.value = this.growth;
    for (const { mesh, piece } of this.pieces) {
      const [x0, x1] = [this.edges.across[piece.left], this.edges.across[piece.right]];
      const [z0, z1] = [this.edges.down[piece.top], this.edges.down[piece.bottom]];
      const tall = (piece.high - this.map.floor) * this.raise;
      mesh.geometry.boundingSphere.center.set((x0 + x1 - this.size.x) / 2, tall / 2,
        (z0 + z1 - this.size.z) / 2);
      mesh.geometry.boundingSphere.radius = Math.hypot(x1 - x0, tall, z1 - z0) / 2;
    }
  }

  colours({ high, horizon, low, mark }) {
    this.values.uHigh.value = plain(high);
    this.values.uHorizon.value = plain(horizon);
    this.values.uLow.value = plain(low);
    this.values.uHaze.value = linear(horizon);
    this.values.uMark.value = linear(mark);
  }

  setLine(from, to) { // places in scene metres
    this.values.uHasLine.value = from && to ? 1 : 0;
    if (from && to) {
      this.values.uLine.value.set(from.x + this.size.x / 2, from.z + this.size.z / 2,
        to.x + this.size.x / 2, to.z + this.size.z / 2);
    }
  }

  // Water over the pixels that `flood` reaches at a level, or no water without it.
  setWater(flood, level) {
    const { values, factor, map } = this;
    this.waterLevel = flood ? level : map.floor;
    this.water.visible = this.waterEdge.visible = Boolean(flood);
    if (this.flood !== flood) {
      this.flood = flood;
      values.uPass.value?.dispose();
      values.uPass.value = null;
      if (!flood) return;
      const { rows, columns } = this.entry.tiles;
      const passed = new Uint16Array(rows * columns); // of the pixel that stands for each tile
      for (let r = 0, i = 0; r < rows; r++) {
        const row = Math.min(map.shape[0] - 1, r * factor + (factor >> 1));
        for (let c = 0; c < columns; c++) {
          passed[i++] = flood.pass[row * map.shape[1]
            + Math.min(map.shape[1] - 1, c * factor + (factor >> 1))];
        }
      }
      const texture = new DataTexture(passed, columns, rows, RedIntegerFormat, UnsignedShortType);
      texture.needsUpdate = true;
      values.uPass.value = texture;
    }
    if (!flood) return;
    this.waterEdge.geometry = this.entry.cut;
    values.uLevel.value = level;
    values.uLimit.value = flood.limit(level);
  }

  // Marks the places of a `Landing` where something could land, or none without it.
  setPlaces(landing, covered) {
    const { values, size } = this;
    values.uPlaces.value?.dispose();
    values.uPlaces.value = null;
    values.uHasPlaces.value = landing ? 1 : 0;
    if (!landing) return;
    const { rows, columns, cell: [down, across] } = landing;
    const texture = new DataTexture(covered.map((v) => 255 * v), columns, rows, RedFormat,
      UnsignedByteType);
    texture.minFilter = texture.magFilter = LinearFilter;
    texture.unpackAlignment = 1;
    texture.needsUpdate = true;
    values.uPlaces.value = texture;
    values.uPlacesScale.value.set(size.x / (columns * across), size.z / (rows * down));
  }

  setPick(pixel) {
    if (!pixel) { this.values.uPick.value.set(1e6, 1e6, -1e6, -1e6); return; }
    const [down, across] = this.map.pixel;
    this.values.uPick.value.set(pixel.column * across, pixel.row * down,
      (pixel.column + 1) * across, (pixel.row + 1) * down);
  }

  setSize(width, height, ratio) {
    this.renderer.setPixelRatio(ratio);
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.lowerBy(this.lower);
  }

  // Moves the picture down by a share of its height, to make room for a card on a phone.
  lowerBy(share) {
    this.lower = share;
    const { aspect } = this.camera;
    if (share) this.camera.setViewOffset(aspect, 1, 0, -share, aspect, 1);
    else this.camera.clearViewOffset();
    this.camera.updateProjectionMatrix();
  }

  render() {
    const { camera, values } = this;
    // The depth range follows the camera, so that nothing near is cut off and far edges do not
    // flicker. `reach` is the free space that navigation keeps around the camera.
    const highest = this.levelToScene(this.surface.pieces.reduce((h, p) => Math.max(h, p.high),
      this.waterLevel));
    camera.near = Math.max(this.reach / 2, (camera.position.y - highest) / 2);
    camera.far = camera.position.length() + 2 * this.diagonal + highest;
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    values.uEye.value.copy(camera.position);
    values.uFromScreen.value.copy(camera.matrixWorld).multiply(camera.projectionMatrixInverse);
    this.renderer.render(this.group, camera);
  }

  // A PNG of the scene without the controls.
  capture(width, height) {
    const before = [this.canvas.clientWidth, this.canvas.clientHeight,
      this.renderer.getPixelRatio()];
    const { lower } = this;
    this.lower = 0;
    const most = Math.min(4096, this.renderer.capabilities.maxTextureSize);
    this.setSize(Math.min(most, Math.round(width)), Math.min(most, Math.round(height)), 1);
    this.render();
    const picture = this.canvas.toDataURL("image/png");
    this.lower = lower;
    if (before[0] && before[1]) {
      this.setSize(...before);
      this.render();
    }
    return picture;
  }

  levelToScene(level) {
    return (level - this.map.floor) * this.raise;
  }

  // Scene height of the highest thing within `radius` of a scene place, or of the water there.
  highestNear(x, z, radius) {
    const top = this.surface.highestNear(x + this.size.x / 2, z + this.size.z / 2, radius);
    return this.levelToScene(top < this.waterLevel && this.isWet(x, z) ? this.waterLevel : top);
  }

  isWet(x, z) {
    if (Math.abs(x) > this.size.x / 2 || Math.abs(z) > this.size.z / 2) return false;
    const { row, column } = this.pixelOf({ x, z });
    return !Number.isNaN(this.flood.depthAt(row, column, this.waterLevel));
  }

  // The pixel of the photo under a point of the screen (-1 to 1, up is positive).
  pick(screenX, screenY) {
    this.camera.updateMatrixWorld();
    const origin = this.camera.position;
    const ray = new Vector3(screenX, screenY, 0.5).unproject(this.camera).sub(origin).normalize();
    const found = this.surface.hit(
      [origin.x + this.size.x / 2, origin.y / this.raise + this.map.floor,
        origin.z + this.size.z / 2], [ray.x, ray.y / this.raise, ray.z]);
    if (!found) return null;
    const inTile = (tile, place, metres, count) => Math.min(count - 1,
      Math.min((tile + 1) * this.factor - 1,
        Math.max(tile * this.factor, Math.floor(place / metres + 1e-7))));
    const [down, across] = this.map.pixel;
    return { wall: found.wall,
      row: inTile(found.row, found.place[2], down, this.map.shape[0]),
      column: inTile(found.column, found.place[0], across, this.map.shape[1]),
      point: new Vector3(found.place[0] - this.size.x / 2, this.levelToScene(found.place[1]),
        found.place[2] - this.size.z / 2) };
  }

  pixelOf({ x, z }) { // of a scene place
    const [down, across] = this.map.pixel;
    return { row: Math.min(this.map.shape[0] - 1, Math.floor((z + this.size.z / 2) / down)),
      column: Math.min(this.map.shape[1] - 1, Math.floor((x + this.size.x / 2) / across)) };
  }

  // The drawn point in the middle of a pixel.
  pointOf(row, column) {
    const x = (column + 0.5) * this.map.pixel[1];
    const z = (row + 0.5) * this.map.pixel[0];
    const [r, c] = this.surface.tileAt(x, z);
    const known = !Number.isNaN(this.surface.heights[r * this.surface.columns + c]);
    const level = known ? this.surface.levelIn(r, c, x, z) : this.map.floor;
    return new Vector3(x - this.size.x / 2, this.levelToScene(level), z - this.size.z / 2);
  }

  // Where a scene point is on the canvas, in CSS pixels, and whether something hides it.
  onScreen(point) {
    const p = point.clone().project(this.camera);
    const [x, y] = [(p.x + 1) / 2 * this.canvas.clientWidth,
      (1 - p.y) / 2 * this.canvas.clientHeight];
    const ahead = p.z < 1 && Math.abs(p.x) < 1.1 && Math.abs(p.y) < 1.1;
    if (!ahead) return { x, y, ahead, hidden: true };
    const first = this.pick(p.x, p.y);
    const [near, far] = [first?.point ?? point, point]
      .map((place) => place.distanceTo(this.camera.position));
    return { x, y, ahead, hidden: near < far * 0.995 - this.reach };
  }
}
