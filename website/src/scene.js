import {
  BufferAttribute, BufferGeometry, BoxGeometry, ClampToEdgeWrapping, DataTexture, DataUtils, DoubleSide,
  FloatType, GLSL3, HalfFloatType, InstancedBufferAttribute, InstancedBufferGeometry, LinearFilter,
  LinearMipmapLinearFilter, Mesh, NearestFilter, PerspectiveCamera, PlaneGeometry, RGBAFormat,
  RawShaderMaterial, Scene, SRGBColorSpace, Texture, Vector2, Vector3, Vector4, WebGLRenderer,
  WebGLRenderTarget, Color,
} from "three";
import { Surface, blurred, sharpened } from "../../viewer/src/surface.js";
import { halved, scanOrder } from "./data.js";
import { BLOCKS, CEILING, FLOOR, SHEET } from "./shaders.js";

const JUMP = 1.1; // metres: a larger step between neighbours becomes a wall
const HAZE = new Color("#e6edef");
const MARK = new Color("#c80f73");
// From low to high. Used for the height above ground and for the elevation model.
const RAMP = ["#f1ecdc", "#d5de9f", "#8fc673", "#38a884", "#2488b4", "#4b63c0", "#8f45ad", "#cf3a80"];

function table() {
  const colours = RAMP.map((code) => new Color(code));
  const data = new Float32Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const x = (i / 255) * (colours.length - 1);
    const k = Math.min(colours.length - 2, Math.floor(x));
    const c = colours[k].clone().lerp(colours[k + 1], x - k);
    data.set([c.r, c.g, c.b, 1], 4 * i);
  }
  return grid(data, 256, 1);
}

// Numbers as a texture: `data` holds four for each cell. North is the first row, at v = 0.
function grid(data, columns, rows, full = false, filter = LinearFilter) {
  const stored = full ? data : Uint16Array.from(data, (v) => DataUtils.toHalfFloat(
    Math.max(-65000, Math.min(65000, v))));
  const texture = new DataTexture(stored, columns, rows, RGBAFormat, full ? FloatType : HalfFloatType);
  texture.minFilter = texture.magFilter = filter;
  texture.wrapS = texture.wrapT = ClampToEdgeWrapping;
  texture.needsUpdate = true;
  return texture;
}

function picture({ planes, shape: [bands, rows, columns] }, sharp) {
  const data = new Uint8Array(rows * columns * 4).fill(255);
  for (let i = 0; i < rows * columns; i++) {
    for (let b = 0; b < bands; b++) data[4 * i + b] = planes[b * rows * columns + i];
  }
  const texture = new DataTexture(data, columns, rows, RGBAFormat);
  texture.minFilter = LinearFilter;
  texture.magFilter = sharp ? NearestFilter : LinearFilter;
  texture.needsUpdate = true;
  return texture;
}

const flatNumbers = (layer) => ({ ...layer, heights: Float32Array.from(layer.heights,
  (v) => (Number.isNaN(v) ? 0 : v)) });

// Slope to the east and south. A jump is a wall, not a slope.
function slopes(heights, rows, columns, cell, jump) {
  const [east, south] = [new Float32Array(heights.length), new Float32Array(heights.length)];
  const step = (a, b) => (Math.abs(b - a) <= jump ? b - a : 0);
  for (let r = 0, i = 0; r < rows; r++) {
    for (let c = 0; c < columns; c++, i++) {
      east[i] = ((c ? step(heights[i - 1], heights[i]) : 0)
        + (c < columns - 1 ? step(heights[i], heights[i + 1]) : 0)) / (2 * cell);
      south[i] = ((r ? step(heights[i - columns], heights[i]) : 0)
        + (r < rows - 1 ? step(heights[i], heights[i + columns]) : 0)) / (2 * cell);
    }
  }
  return [blurred(east, rows, columns, 1), blurred(south, rows, columns, 1)];
}

// One surface that can rise: ours, or the one of the laser.
class Sheet {
  constructor(stage, above, terrain, { sharpen, size }) {
    const { rows, columns } = above;
    const [down, across] = [size[1] / rows, size[0] / columns];
    this.size = size;
    const tiles = sharpen ? sharpened(above, down, across) : above;
    const lines = (count, step) => Float32Array.from({ length: count + 1 }, (_, i) => i * step);
    const surface = new Surface({ heights: tiles.heights, rows, columns },
      { down: lines(rows, down), across: lines(columns, across) }, JUMP * Math.max(1, across), -1);
    this.geometry = this.build(surface, terrain, rows, columns);

    const count = rows * columns;
    const [a, b] = slopes(tiles.heights, rows, columns, across, JUMP * Math.max(1, across));
    const [c, d] = slopes(terrain, rows, columns, across, 1e9);
    const [facing, levels, only] = [0, 0, 0].map(() => new Float32Array(4 * count));
    this.highest = 0;
    this.top = 0;
    for (let i = 0; i < count; i++) {
      const h = Number.isNaN(tiles.heights[i]) ? 0 : tiles.heights[i];
      facing.set([a[i] || 0, b[i] || 0, c[i] || 0, d[i] || 0], 4 * i);
      levels.set([h, terrain[i], 0, 1], 4 * i);
      only[4 * i] = h;
      this.highest = Math.max(this.highest, h + terrain[i]);
      this.top = Math.max(this.top, h);
    }
    this.tiles = { heights: tiles.heights, terrain, rows, columns };
    this.facing = grid(facing, columns, rows);
    this.levels = grid(levels, columns, rows, stage.fine);
    this.above = grid(only, columns, rows);
    this.ceiling = new WebGLRenderTarget(columns, rows, { type: stage.fine ? FloatType : HalfFloatType,
      format: RGBAFormat, minFilter: LinearFilter, magFilter: LinearFilter, depthBuffer: false });
  }

  build(surface, terrain, rows, columns) {
    const corners = surface.levels.length;
    const walls = surface.wallPlaces.length / 4;
    const cell = new Float32Array(2 * (corners + walls));
    const level = new Float32Array(2 * (corners + walls));
    const wall = new Int8Array(4 * (corners + walls));
    const ground = (x, y) => { // between the four cells around a place
      const [px, py] = [x - 0.5, y - 0.5];
      const [c, r] = [Math.floor(px), Math.floor(py)];
      const at = (i, j) => terrain[Math.min(rows - 1, Math.max(0, j)) * columns
        + Math.min(columns - 1, Math.max(0, i))];
      const [u, v] = [px - c, py - r];
      return (at(c, r) * (1 - u) + at(c + 1, r) * u) * (1 - v)
        + (at(c, r + 1) * (1 - u) + at(c + 1, r + 1) * u) * v;
    };
    for (let i = 0; i < corners; i++) {
      const [x, y] = [surface.cells[2 * i], surface.cells[2 * i + 1]];
      cell[2 * i] = x; cell[2 * i + 1] = y;
      level[2 * i] = surface.levels[i]; level[2 * i + 1] = ground(x, y);
      wall[4 * i] = -1;
    }
    for (let i = 0; i < walls; i++) {
      const j = corners + i;
      const [x, y, h] = surface.wallPlaces.subarray(4 * i, 4 * i + 3);
      const [side, cut] = [surface.wallKinds[4 * i], surface.wallKinds[4 * i + 1]];
      cell[2 * j] = x; cell[2 * j + 1] = y;
      level[2 * j] = h; level[2 * j + 1] = ground(x, y);
      wall.set([side, cut && i % 4 > 1 ? 1 : 0, cut, 0], 4 * j);
    }
    const index = new Uint32Array(surface.faces.length + surface.wallFaces.length);
    index.set(surface.faces);
    for (let i = 0; i < surface.wallFaces.length; i++) {
      index[surface.faces.length + i] = surface.wallFaces[i] + corners;
    }
    const geometry = new BufferGeometry();
    geometry.setAttribute("cell", new BufferAttribute(cell, 2));
    geometry.setAttribute("level", new BufferAttribute(level, 2));
    geometry.setAttribute("wall", new BufferAttribute(wall, 4));
    geometry.setIndex(new BufferAttribute(index, 1));
    return geometry;
  }

  free() {
    for (const thing of [this.geometry, this.facing, this.levels, this.above, this.ceiling]) thing.dispose();
  }
}

export class Stage {
  constructor(canvas) {
    this.renderer = new WebGLRenderer({ canvas, antialias: true, alpha: true,
      powerPreference: "high-performance", preserveDrawingBuffer: false });
    this.renderer.autoClear = false;
    this.renderer.setClearColor(0, 0);
    const gl = this.renderer.getContext();
    this.fine = Boolean(gl.getExtension("OES_texture_float_linear")
      && gl.getExtension("EXT_color_buffer_float"));
    this.camera = new PerspectiveCamera(25, 1, 1, 10000);
    this.table = table();
    this.scene = new Scene();
    this.lights = new Scene();
    const shared = this.shared = {
      uSun: { value: new Vector3(-0.62, 0.62, -0.48).normalize() }, uSize: { value: new Vector2(1, 1) },
      uWave: { value: 1 }, uScan: { value: 0 }, uOrder: { value: null },
      uLift: { value: new Vector2(1, 1) }, uGround: { value: new Vector2(1, 1) },
      uTable: { value: this.table }, uHaze: { value: HAZE }, uEye: { value: new Vector3() },
      uFar: { value: 1 },
    };
    const material = (shader, own = {}, more = {}) => new RawShaderMaterial({ glslVersion: GLSL3,
      vertexShader: shader.vertex, fragmentShader: shader.fragment, uniforms: { ...shared, ...own }, ...more });
    const sheet = () => material(SHEET, {
      uCells: { value: new Vector2() }, uGap: { value: 0 }, uFoot: { value: 0 }, uShade: { value: 1 },
      uPaint: { value: [0, 0] }, uTop: { value: new Vector2(10, 0) }, uPhoto: { value: null },
      uPatches: { value: null }, uKinds: { value: null }, uFacing: { value: null }, uSky: { value: null },
      uCeiling: { value: null }, uAbove: { value: null }, uDifference: { value: null },
      uWindow: { value: new Vector4() }, uHasWindow: { value: 0 }, uMark: { value: MARK },
      uKeep: { value: new Vector2(0, 1) }, uGain: { value: 1.4 }, uAlpha: { value: 1 },
    }, { side: DoubleSide });
    this.ours = new Mesh(new BufferGeometry(), sheet());
    this.theirs = new Mesh(new BufferGeometry(), sheet());
    this.blocks = new Mesh(new BufferGeometry(), material(BLOCKS, { uCount: { value: new Vector2() },
      uFoot: { value: 0 }, uGrow: { value: 1 }, uClose: { value: 0 }, uDown: { value: 0 },
      uRange: { value: new Vector2() }, uAlpha: { value: 1 } }));
    const plane = new PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
    this.floor = new Mesh(plane, material(FLOOR, { uLevel: { value: 0 }, uStrength: { value: 0.3 },
      uSoft: { value: 1 } }, { transparent: true, depthWrite: false }));
    this.floor.renderOrder = -1;
    for (const mesh of [this.floor, this.blocks, this.ours, this.theirs]) {
      mesh.frustumCulled = false;
      this.scene.add(mesh);
    }
    const whole = new BufferGeometry();
    whole.setDrawRange(0, 3);
    this.light = new Mesh(whole, material(CEILING, { uLevels: { value: null } },
      { depthTest: false, depthWrite: false }));
    this.light.frustumCulled = false;
    this.lights.add(this.light);
  }

  load({ about, photo, layers }, small = false) {
    this.free();
    const make = (layer) => flatNumbers(small ? halved(layer) : layer);
    const size = about.size_m;
    const above = make(layers.above);
    const { rows, columns } = above;
    const count = rows * columns;
    let terrain = new Float32Array(count);
    this.base = 0;
    if (layers.coarse) {
      const [coarse, low, surface] = [layers.coarse, layers.low, layers.surface].map(make);
      this.base = surface.heights.reduce((a, b) => Math.min(a, b), Infinity);
      terrain = coarse.heights.map((v, i) => v - low.heights[i] - this.base);
    }
    this.about = about;
    this.width = Math.max(...size);
    this.sheet = new Sheet(this, above, terrain, { sharpen: true, size });
    const { shared } = this;
    shared.uSize.value.set(...size);
    const order = scanOrder(about.windows);
    const spread = new Float32Array(order.length * 4);
    order.forEach((v, i) => { spread[4 * i] = v; });
    this.order = shared.uOrder.value = grid(spread, 128, 128);

    const texture = this.photo = new Texture(photo);
    texture.flipY = false;
    texture.colorSpace = SRGBColorSpace;
    texture.minFilter = LinearMipmapLinearFilter;
    texture.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
    texture.needsUpdate = true;
    this.pictures = { patches: picture(layers.patches, true), sky: picture({ planes: layers.sky.planes,
      shape: [1, ...layers.sky.shape] }) };
    if (layers.kinds) this.pictures.kinds = picture(layers.kinds);

    if (layers.laser) {
      const laser = make(layers.laser);
      const heights = laser.heights.map((v, i) => (Number.isNaN(layers.laser.heights[i]) ? 0
        : v - this.base));
      this.laser = new Sheet(this, { heights, rows, columns }, new Float32Array(count),
        { sharpen: false, size });
      const ours = make(layers.surface);
      const off = new Float32Array(4 * count);
      for (let i = 0; i < count; i++) off[4 * i] = ours.heights[i] - this.base - heights[i];
      this.pictures.difference = grid(off, columns, rows);
    }
    for (const [mesh, sheet] of [[this.ours, this.sheet], [this.theirs, this.laser]]) {
      if (!sheet) continue;
      mesh.geometry = sheet.geometry;
      const u = mesh.material.uniforms;
      u.uCells.value.set(columns, rows);
      u.uPhoto.value = texture;
      u.uGain.value = about.gain ?? 1.4;
      u.uPatches.value = this.pictures.patches;
      u.uKinds.value = this.pictures.kinds ?? this.pictures.patches;
      u.uSky.value = this.pictures.sky;
      u.uFacing.value = sheet.facing;
      u.uCeiling.value = sheet.ceiling.texture;
      u.uAbove.value = this.sheet.above;
      u.uDifference.value = this.pictures.difference ?? this.order;
      u.uTop.value.set(Math.max(8, about.above_max), 0);
    }
    if (layers.blocks) this.loadBlocks(layers.blocks);
    this.highest = this.sheet.highest;
    this.lit = null;
  }

  loadBlocks({ heights, rows, columns }) {
    const box = new BoxGeometry(1, 1, 1);
    const geometry = new InstancedBufferGeometry();
    geometry.index = box.index;
    geometry.setAttribute("position", box.getAttribute("position"));
    geometry.setAttribute("normal", box.getAttribute("normal"));
    const each = new Float32Array(rows * columns * 3);
    let [low, high] = [Infinity, -Infinity];
    heights.forEach((h, i) => {
      const y = h - this.base;
      each.set([i % columns, Math.floor(i / columns), y], 3 * i);
      [low, high] = [Math.min(low, y), Math.max(high, y)];
    });
    geometry.setAttribute("block", new InstancedBufferAttribute(each, 3));
    this.blocks.geometry = geometry;
    const u = this.blocks.material.uniforms;
    u.uCount.value.set(columns, rows);
    u.uRange.value.set(low, high);
    this.blockTop = high;
    this.hasBlocks = true;
  }

  free() {
    this.sheet?.free();
    this.laser?.free();
    this.photo?.dispose();
    this.order?.dispose();
    for (const texture of Object.values(this.pictures ?? {})) texture.dispose();
    if (this.hasBlocks) this.blocks.geometry.dispose();
    this.sheet = this.laser = this.photo = null;
    this.hasBlocks = false;
  }

  resize(width, height, ratio) {
    this.renderer.setPixelRatio(ratio);
    this.renderer.setSize(width, height, false);
    [this.wide, this.high] = [width, height];
  }

  // `view` comes from phases.js. `turn` and `tilt` are what the visitor added by dragging.
  draw(view, { turn = 0, tilt = 0, wipe = 0.5, paint = null, free = [0, 0, 1, 1] } = {}) {
    if (!this.sheet) return;
    const { width, camera, shared } = this;
    const ground = this.hasBlocks ? view.ground : [0, 0];
    shared.uWave.value = view.wave;
    shared.uScan.value = view.scan;
    shared.uLift.value.set(...view.lift);
    shared.uGround.value.set(...ground);
    const gap = this.hasBlocks ? view.gap * width + (view.gap ? this.blockTop * (view.gap / 0.34) : 0) : 0;
    const thin = 0.012 * width;
    const deep = 0.055 * width;
    const foot = -(thin + (deep - thin) * view.solid);
    const showBlocks = this.hasBlocks && view.blocks > 0.001 && view.sunk < 0.999;

    // The camera looks from a given side. How far away it is follows from the free part of the screen.
    const a = ((view.turn + turn) * Math.PI) / 180;
    const b = (Math.min(88, Math.max(6, view.tilt + tilt)) * Math.PI) / 180;
    const high = this.highest * Math.max(...view.lift) * (Math.max(...ground) ? 1 : 0)
      + this.sheet.top * Math.max(...view.lift) * (Math.max(...ground) ? 0 : 1);
    const low = showBlocks ? -deep : foot;
    const middle = new Vector3(view.look[0] * width, (low + gap + high) / 2, view.look[1] * width);
    const { away, shift } = this.fit(middle, (view.turn * Math.PI) / 180, b, low, gap + high, free);
    camera.position.set(Math.sin(a) * Math.cos(b), Math.sin(b), Math.cos(a) * Math.cos(b))
      .multiplyScalar(away / view.close).add(middle);
    camera.near = away * 0.02;
    camera.far = away * 4;
    camera.aspect = this.wide / this.high;
    camera.setViewOffset(this.wide, this.high, -shift[0] * this.wide / 2, shift[1] * this.high / 2,
      this.wide, this.high);
    camera.lookAt(middle);
    camera.updateMatrixWorld();
    shared.uEye.value.copy(camera.position);
    shared.uFar.value = Math.max(width * 5.5, away * 2.4);

    const useLaser = this.laser && view.laser > 0.001;
    const cut = useLaser ? 1 - (1 - wipe) * view.laser : 1;
    for (const mesh of [this.ours, this.theirs]) {
      const u = mesh.material.uniforms;
      u.uGap.value = gap;
      u.uFoot.value = foot;
      u.uShade.value = view.shade;
      u.uPaint.value = paint === null ? view.paint : [paint, paint];
      u.uHasWindow.value = 0;
    }
    if (view.window !== null) {
      const { windows } = this.about;
      const k = Math.min(windows.length - 1, Math.floor(view.window * 1.03 * windows.length));
      this.ours.material.uniforms.uWindow.value.set(...windows[k]);
      this.ours.material.uniforms.uHasWindow.value = windows.length > 1 ? 1 : 0;
    }
    this.ours.material.uniforms.uKeep.value.set(0, cut);
    this.theirs.material.uniforms.uKeep.value.set(cut, 1);
    this.theirs.visible = Boolean(useLaser);
    this.blocks.visible = Boolean(showBlocks);
    const u = this.blocks.material.uniforms;
    u.uFoot.value = -deep;
    u.uGrow.value = view.blocks;
    u.uClose.value = view.sunk;
    u.uDown.value = view.sunk * 0.06 * width;
    const f = this.floor.material.uniforms;
    f.uLevel.value = (showBlocks ? -deep : foot + gap) - 0.004 * width;
    f.uSoft.value = 0.16 * width;
    f.uStrength.value = 0.34;

    const lit = [view.wave, view.scan, ...view.lift, ...ground, useLaser].join();
    if (lit !== this.lit) {
      this.lit = lit;
      this.shadows(this.sheet);
      if (useLaser) this.shadows(this.laser);
    }
    this.renderer.setRenderTarget(null);
    this.renderer.clear();
    this.renderer.render(this.scene, camera);
  }

  // The distance at which the model just fills `free` (left, top, right, bottom, as shares of the
  // screen), and how far its picture must move to lie in the middle of that.
  fit(middle, turn, tilt, low, high, [left, top, right, bottom]) {
    const [w, h] = this.about.size_m;
    const slope = Math.tan((this.camera.fov * Math.PI) / 360);
    const aspect = this.wide / this.high;
    const toEye = new Vector3(Math.sin(turn) * Math.cos(tilt), Math.sin(tilt), Math.cos(turn) * Math.cos(tilt));
    const aside = new Vector3(Math.cos(turn), 0, -Math.sin(turn));
    const upward = new Vector3().crossVectors(toEye, aside);
    const points = [];
    for (const x of [-w / 2, w / 2]) for (const y of [low, high]) for (const z of [-h / 2, h / 2]) {
      const p = new Vector3(x, y, z).sub(middle);
      points.push([p.dot(aside), p.dot(upward), p.dot(toEye)]);
    }
    let away = 3 * this.width;
    let box;
    for (let i = 0; i < 8; i++) {
      const seen = points.map(([x, y, z]) => [x / (away - z) / slope / aspect, y / (away - z) / slope]);
      const [xs, ys] = [0, 1].map((k) => seen.map((p) => p[k]));
      box = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
      const over = Math.max((box[1] - box[0]) / (2 * (right - left)), (box[3] - box[2]) / (2 * (bottom - top)));
      away *= 1 + (over - 1) * 0.8;
      away = Math.max(away, 0.9 * this.width);
    }
    return { away, shift: [left + right - 1 - (box[0] + box[1]) / 2, 1 - top - bottom - (box[2] + box[3]) / 2] };
  }

  shadows(sheet) {
    this.light.material.uniforms.uLevels.value = sheet.levels;
    this.renderer.setRenderTarget(sheet.ceiling);
    this.renderer.render(this.lights, this.camera);
  }

  // Where a place of the photo (0 to 1) is on the screen, in pixels. `up` is metres above it.
  onScreen([x, y], view, up = 0) {
    const { heights, terrain, rows, columns } = this.sheet.tiles;
    const i = Math.min(rows - 1, Math.floor(y * rows)) * columns + Math.min(columns - 1,
      Math.floor(x * columns));
    const level = heights[i] * view.lift[1] + (this.hasBlocks ? terrain[i] * view.ground[1] : 0);
    const gap = this.hasBlocks && view.gap ? view.gap * this.width + this.blockTop * (view.gap / 0.34) : 0;
    const [w, h] = this.about.size_m;
    const place = new Vector3((x - 0.5) * w, level + gap + up, (y - 0.5) * h).project(this.camera);
    return [(place.x + 1) / 2 * this.wide, (1 - place.y) / 2 * this.high];
  }
}
