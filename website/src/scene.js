import {
  BufferAttribute, BufferGeometry, BoxGeometry, ClampToEdgeWrapping, Color, DataTexture, DoubleSide, FloatType,
  GLSL3, HalfFloatType, InstancedBufferAttribute, InstancedBufferGeometry, LinearFilter, LinearMipmapLinearFilter,
  Mesh, NearestFilter, PerspectiveCamera, PlaneGeometry, RGBAFormat, RGFormat, RawShaderMaterial, RedFormat, Scene,
  SRGBColorSpace, Texture, UnsignedByteType, Vector2, Vector3, Vector4, WebGLRenderer, WebGLRenderTarget,
} from "three";
import { half } from "./prepare.js";
import { BLOCKS, CEILING, FLOOR, SHEET } from "./shaders.js";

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
  return grid(Uint16Array.from(data, half), 256, 1);
}

// Numbers as a texture. North is the first row, at v = 0. The copy in the memory of the page is let
// go as soon as the graphics card has its own.
function grid(data, columns, rows, format = RGBAFormat, filter = LinearFilter) {
  const type = data instanceof Uint8Array ? UnsignedByteType : data instanceof Uint16Array ? HalfFloatType : FloatType;
  const texture = new DataTexture(data, columns, rows, format, type);
  texture.minFilter = LinearFilter;
  texture.magFilter = filter;
  texture.wrapS = texture.wrapT = ClampToEdgeWrapping;
  texture.unpackAlignment = 1;
  texture.needsUpdate = true;
  texture.onUpdate = () => { texture.image = { data: null, width: columns, height: rows }; };
  return texture;
}

function buffer(data, size, Kind = BufferAttribute) {
  return new Kind(data, size).onUpload(function gone() { this.array = null; });
}

class Sheet {
  constructor(ready, fine) {
    const { rows, columns, cell, level, wall, index } = ready;
    this.geometry = new BufferGeometry();
    this.geometry.setAttribute("cell", buffer(cell, 2));
    this.geometry.setAttribute("level", buffer(level, 2));
    this.geometry.setAttribute("wall", buffer(wall, 4));
    this.geometry.setIndex(new BufferAttribute(index, 1));
    [this.highest, this.top] = [ready.highest, ready.top];
    this.tiles = { heights: ready.heights, terrain: ready.terrain, rows, columns };
    this.facing = grid(ready.facing, columns, rows);
    this.levels = grid(ready.levels, columns, rows, RGFormat);
    this.above = grid(ready.above, columns, rows, RedFormat);
    this.ceiling = new WebGLRenderTarget(columns, rows, { type: fine ? FloatType : HalfFloatType,
      format: RedFormat, minFilter: LinearFilter, magFilter: LinearFilter, depthBuffer: false });
    this.bytes = cell.byteLength + level.byteLength + wall.byteLength + index.byteLength + rows * columns * 22;
  }

  free() {
    for (const thing of [this.geometry, this.facing, this.levels, this.above, this.ceiling]) thing.dispose();
  }
}

// Everything the graphics card holds for one place.
class Model {
  constructor(about, photo, ready, renderer, fine) {
    Object.assign(this, { about, size: ready.size, base: ready.base, rows: ready.rows, columns: ready.columns });
    this.sheet = new Sheet(ready.sheet, fine);
    this.laser = ready.laser ? new Sheet(ready.laser, fine) : null;
    this.order = grid(ready.order, 128, 128, RedFormat);
    const texture = this.photo = new Texture(photo);
    texture.flipY = false;
    texture.colorSpace = SRGBColorSpace;
    texture.minFilter = LinearMipmapLinearFilter;
    texture.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    texture.needsUpdate = true;
    const picture = ({ data, rows, columns }, filter) => grid(data, columns, rows, RGBAFormat, filter);
    this.pictures = { patches: picture(ready.pictures.patches, NearestFilter), sky: picture(ready.pictures.sky) };
    if (ready.pictures.kinds) this.pictures.kinds = picture(ready.pictures.kinds);
    if (ready.difference) this.pictures.difference = grid(ready.difference, this.columns, this.rows, RedFormat);
    if (ready.blocks) {
      const { each, low, high, columns, rows } = ready.blocks;
      const box = new BoxGeometry(1, 1, 1);
      const geometry = new InstancedBufferGeometry();
      geometry.index = box.index;
      geometry.setAttribute("position", box.getAttribute("position"));
      geometry.setAttribute("normal", box.getAttribute("normal"));
      geometry.setAttribute("block", new InstancedBufferAttribute(each, 3));
      this.blocks = { geometry, low, high, count: [columns, rows] };
    }
    this.bytes = this.sheet.bytes + (this.laser?.bytes ?? 0) + photo.width * photo.height * 5.4;
    // Handing over is split into steps, so that none of them takes longer than a picture or two.
    const all = (thing) => [thing.facing, thing.levels, thing.above];
    this.waiting = [this.photo, ...all(this.sheet), ...(this.laser ? all(this.laser) : []), this.order,
      ...Object.values(this.pictures), this.sheet.geometry, this.laser?.geometry].filter(Boolean);
  }

  free() {
    for (const thing of [this.sheet, this.laser]) thing?.free();
    for (const thing of [this.photo, this.order, this.blocks?.geometry, ...Object.values(this.pictures)]) thing?.dispose();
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
    this.probe = new Mesh(new BufferGeometry(), sheet());
    this.probe.frustumCulled = false;
    this.trial = new Scene();
    this.trial.add(this.probe);
    this.point = new WebGLRenderTarget(1, 1);
    this.renderer.compile(this.scene, this.camera); // while the first place is still on its way
    this.renderer.compile(this.lights, this.camera);
  }

  model(about, photo, ready) {
    return new Model(about, photo, ready, this.renderer, this.fine);
  }

  // Gives the graphics card one more part of a place. False when it has everything.
  handOver(model) {
    const thing = model.waiting.shift();
    if (!thing) return false;
    if (thing.isTexture) this.renderer.initTexture(thing);
    else {
      // Shapes are only taken over when they are drawn: here one triangle, on a target of one point.
      this.probe.geometry = thing;
      const { start, count } = thing.drawRange;
      thing.setDrawRange(0, 3);
      this.renderer.setRenderTarget(this.point);
      this.renderer.render(this.trial, this.camera);
      this.renderer.setRenderTarget(null);
      thing.setDrawRange(start, count);
    }
    if (thing === model.photo) {
      const { width, height } = thing.image;
      thing.image.close?.();
      thing.image = { width, height };
    }
    return true;
  }

  use(model) {
    while (this.handOver(model));
    const { about, sheet, laser, pictures, blocks, size } = model;
    Object.assign(this, { about, sheet, laser, base: model.base, width: Math.max(...size), highest: sheet.highest,
      hasBlocks: Boolean(blocks), lit: null });
    this.shared.uSize.value.set(...size);
    this.shared.uOrder.value = model.order;
    for (const [mesh, from] of [[this.ours, sheet], [this.theirs, laser]]) {
      if (!from) continue;
      mesh.geometry = from.geometry;
      const u = mesh.material.uniforms;
      u.uCells.value.set(model.columns, model.rows);
      u.uPhoto.value = model.photo;
      u.uGain.value = about.gain ?? 1.4;
      u.uPatches.value = pictures.patches;
      u.uKinds.value = pictures.kinds ?? pictures.patches;
      u.uSky.value = pictures.sky;
      u.uFacing.value = from.facing;
      u.uCeiling.value = from.ceiling.texture;
      u.uAbove.value = sheet.above;
      u.uDifference.value = pictures.difference ?? model.order;
      u.uTop.value.set(Math.max(8, about.above_max), 0);
    }
    if (blocks) {
      this.blocks.geometry = blocks.geometry;
      this.blocks.material.uniforms.uCount.value.set(...blocks.count);
      this.blocks.material.uniforms.uRange.value.set(blocks.low, blocks.high);
      this.blockTop = blocks.high;
    }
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
