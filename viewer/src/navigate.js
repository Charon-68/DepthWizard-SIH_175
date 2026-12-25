// Moving the camera: orbit around the scene, fly through it, or be guided through it.
// Whatever moves the camera, it ends in `stayAbove`, so nobody ends up inside a house.

import { Vector3 } from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const STILL = 1e-4;
const ease = (t) => (t < 0.5 ? 4 * t ** 3 : 1 - (2 - 2 * t) ** 3 / 2);
const mix = (a, b, t) => a + (b - a) * t;

export class Navigator {
  constructor(view, calm, heightAbove) {
    this.view = view;
    this.calm = calm; // a function: true when the person asked for less motion
    this.heightAbove = heightAbove; // reads the map, for the labels of the tour
    this.mode = "orbit";
    this.keys = new Set();
    this.speed = new Vector3();
    this.pace = 1; // the person's own speed setting
    this.target = new Vector3();
    [this.yaw, this.pitch] = [0, 0];
    const metre = view.map.known ? 1 : view.diagonal / 500;
    const tile = Math.max(view.edges.across[1], view.edges.down[1]);
    this.reach = Math.max(0.6 * metre, 0.75 * tile); // free space around the camera
    this.eye = Math.max(1.7 * metre, tile); // height of the eyes above the surface
    view.reach = this.reach;

    this.orbit = new OrbitControls(view.camera, view.canvas);
    Object.assign(this.orbit, { enableDamping: true, dampingFactor: 0.12, zoomToCursor: true,
      screenSpacePanning: false, maxPolarAngle: Math.PI * 0.495, rotateSpeed: 0.7,
      minDistance: 6 * this.eye, maxDistance: 3 * view.diagonal });
    this.listen();
  }

  // The first view: the whole photo, seen from the south at a slant. The point to turn around lies a
  // little in front of the middle, where the scene fills the window best.
  get overview() {
    let best = null;
    for (const share of [0, 0.05, 0.1, 0.15, 0.2]) {
      const target = new Vector3(0, 0, share * this.view.size.z);
      const position = this.backUntilSeen(target, new Vector3(-0.36, 0.72, 0.8));
      const away = position.distanceTo(target);
      if (!best || away < best.away) best = { target, position, away };
    }
    return best;
  }

  // How far to step back in a direction until all corners of the scene fit above the buttons.
  backUntilSeen(target, way) {
    const { camera, size, diagonal, map } = this.view;
    const tall = this.view.levelToScene(map.ranges.height[1]);
    const probe = camera.clone();
    probe.clearViewOffset();
    way.normalize();
    let [near, far] = [0.2 * diagonal, 6 * (diagonal + tall)];
    for (let i = 0; i < 24; i++) {
      const middle = (near + far) / 2;
      probe.position.copy(target).addScaledVector(way, middle);
      probe.near = diagonal / 1000;
      probe.far = 20 * (diagonal + tall);
      probe.updateProjectionMatrix();
      probe.lookAt(target);
      probe.updateMatrixWorld();
      const fits = [-1, 1].every((x) => [-1, 1].every((z) => [0, tall].every((y) => {
        const p = new Vector3((x * size.x) / 2, y, (z * size.z) / 2).project(probe);
        return Math.abs(p.x) < 0.95 && p.y < 0.86 && p.y > -0.74;
      })));
      if (fits) far = middle; else near = middle;
    }
    return way.multiplyScalar(far).add(target);
  }

  // Straight above, where the scene looks like the photo it came from.
  get above() {
    const { camera, size } = this.view;
    const tall = Math.tan((camera.fov * Math.PI) / 360);
    const needed = 1.06 * Math.max((0.5 * size.x) / (tall * camera.aspect), (0.5 * size.z) / tall);
    return { position: new Vector3(0, needed, needed * 1e-3), target: new Vector3() };
  }

  place({ position, target }) {
    this.view.camera.position.copy(position);
    this.target.copy(target);
    this.look();
  }

  look() {
    this.view.camera.lookAt(this.target);
    this.orbit.target.copy(this.target);
    this.readAngles();
  }

  readAngles() {
    const way = this.view.camera.getWorldDirection(new Vector3());
    this.yaw = Math.atan2(way.x, -way.z);
    this.pitch = Math.asin(Math.max(-1, Math.min(1, way.y)));
  }

  glideTo(goal, seconds = 1.1, along = null) {
    if (this.calm()) seconds = 0;
    this.glide = { goal, seconds, along, time: 0, position: this.view.camera.position.clone(),
      target: this.target.clone() };
    if (!seconds) this.moveGlide(0);
  }

  moveGlide(dt) {
    const { goal, seconds, along, position, target } = this.glide;
    this.glide.time += dt;
    const t = seconds ? Math.min(1, this.glide.time / seconds) : 1;
    this.view.camera.position.lerpVectors(position, goal.position, ease(t));
    this.target.lerpVectors(target, goal.target, ease(t));
    along?.(t);
    if (t >= 1) this.glide = null;
    this.look();
  }

  stopGlide() {
    this.glide?.along?.(1);
    this.glide = null;
  }

  setMode(mode, { stay = false } = {}) {
    if (mode === this.mode) return;
    const before = this.mode;
    this.stopGlide();
    this.mode = mode;
    this.speed.set(0, 0, 0);
    this.keys.clear();
    this.orbit.enabled = mode === "orbit";
    const { camera, diagonal } = this.view;
    if (mode === "orbit") {
      // Turn around the place in the middle of the picture, so that nothing jumps.
      const way = camera.getWorldDirection(new Vector3());
      const seen = this.view.pick(0, 0)?.point
        ?? camera.position.clone().addScaledVector(way, diagonal / 4);
      this.target.copy(this.inside(seen));
      this.look();
    }
    if (mode === "fly") {
      this.readAngles();
      if (!stay && before === "orbit" && camera.position.y > 0.2 * diagonal) this.descend();
    }
    if (mode === "tour") this.startTour();
  }

  inside(point) {
    const { size } = this.view;
    point.x = Math.max(-size.x / 2, Math.min(size.x / 2, point.x));
    point.z = Math.max(-size.z / 2, Math.min(size.z / 2, point.z));
    return point;
  }

  // From the overview down to where flying feels like flying: over a low and open place inside the
  // photo, on the side of the viewer, with a free view towards the middle.
  descend() {
    const { camera, diagonal, size } = this.view;
    const near = (x, z, radius) => this.view.highestNear(x, z, radius * diagonal);
    const back = camera.position.clone().sub(this.target).setY(0).normalize();
    let best = null;
    for (let i = 1; i < 12; i++) {
      for (let j = 1; j < 12; j++) {
        const [x, z] = [(i / 12 - 0.5) * size.x, (j / 12 - 0.5) * size.z];
        const away = Math.hypot(x, z) / diagonal;
        if (away < 0.2 || (x * back.x + z * back.z) / diagonal < 0.12) continue;
        const y = Math.max(near(x, z, 0.02) + 3 * this.eye, near(x, z, 0.05) + this.eye);
        let blocked = 0;
        for (let t = 0.1; t < 0.8; t += 0.1) {
          blocked += Math.max(0, near(x * (1 - t), z * (1 - t), 0.02) - y);
        }
        const rank = y + 2 * blocked + 0.15 * diagonal * Math.abs(away - 0.33);
        if (!best || rank < best.rank) best = { rank, x, y, z };
      }
    }
    const position = best ? new Vector3(best.x, best.y + 0.02 * diagonal, best.z)
      : new Vector3(0, near(0, 0, 0.05) + 3 * this.eye, 0.3 * size.z);
    const target = new Vector3(0, position.y - 0.05 * diagonal, 0);
    this.glideTo({ position, target }, 1.6);
  }

  update(dt) {
    if (this.glide) {
      this.moveGlide(dt);
      this.stayAbove();
      return true;
    }
    if (this.mode === "tour") return this.moveTour(dt);
    if (this.mode === "fly") return this.fly(dt);
    const old = this.view.camera.position.clone();
    const [turn, tilt, zoom] = [this.axis("ArrowLeft", "ArrowRight"),
      this.axis("ArrowDown", "ArrowUp"), this.axis("Minus", "Equal")];
    if (turn) this.orbit.rotateLeft(-turn * dt * 1.2);
    if (tilt) this.orbit.rotateUp(tilt * dt * 0.9);
    if (zoom) this.orbit[zoom > 0 ? "dollyIn" : "dollyOut"](0.4 ** dt);
    const moved = this.orbit.update(dt);
    this.inside(this.orbit.target);
    this.target.copy(this.orbit.target);
    this.stayAbove();
    return moved || old.distanceToSquared(this.view.camera.position) > STILL * this.reach ** 2;
  }

  stayAbove() {
    const { camera } = this.view;
    const { x, z } = camera.position;
    const lowest = this.view.highestNear(x, z, this.reach) + (this.mode === "orbit"
      ? this.reach * 1.5 : this.eye);
    if (camera.position.y >= lowest) return;
    camera.position.y = lowest;
    if (this.mode !== "fly") camera.lookAt(this.target);
  }

  axis(minus, plus) {
    return (this.keys.has(plus) ? 1 : 0) - (this.keys.has(minus) ? 1 : 0);
  }

  get metresPerSecond() {
    const { camera, diagonal } = this.view;
    const free = camera.position.y - this.view.highestNear(camera.position.x, camera.position.z,
      this.reach);
    return this.pace * (diagonal / 45 + 0.6 * Math.max(0, free));
  }

  fly(dt) {
    const { camera, size, diagonal } = this.view;
    const ahead = Math.max(-1, Math.min(1, this.axis("KeyS", "KeyW")
      + this.axis("ArrowDown", "ArrowUp")));
    const right = Math.max(-1, Math.min(1, this.axis("KeyA", "KeyD")
      + this.axis("ArrowLeft", "ArrowRight")));
    const up = Math.max(-1, Math.min(1, this.axis("KeyQ", "KeyE") + this.axis("Shift", "Space")));
    const [sin, cos] = [Math.sin(this.yaw), Math.cos(this.yaw)];
    const wish = new Vector3(sin * ahead + cos * right, up * 0.7, -cos * ahead + sin * right);
    if (wish.length() > 1) wish.normalize();
    wish.multiplyScalar(this.metresPerSecond);
    this.speed.lerp(wish, 1 - Math.exp(-dt * 7)); // soft start and stop
    const pushed = ahead || right || up;
    if (!pushed && this.speed.length() < 0.002 * diagonal) this.speed.set(0, 0, 0);

    const p = camera.position;
    const steps = Math.min(40, Math.ceil((Math.hypot(this.speed.x, this.speed.z) * dt)
      / (0.8 * this.reach)) || 1);
    this.blocked = false;
    for (let i = 0; i < steps; i++) {
      p.y += (this.speed.y * dt) / steps;
      for (const k of ["x", "z"]) { // each way on its own: the camera slides along a wall
        const next = p.clone();
        next[k] += (this.speed[k] * dt) / steps;
        const floor = this.view.highestNear(next.x, next.z, this.reach) + this.eye;
        if (floor > p.y + this.eye * 0.8) {
          this.blocked = this.blocked || pushed;
          this.speed[k] = 0;
        } else {
          p[k] = next[k];
        }
      }
      this.stayAbove();
    }
    const far = 0.6 * diagonal;
    p.x = Math.max(-size.x / 2 - far, Math.min(size.x / 2 + far, p.x));
    p.z = Math.max(-size.z / 2 - far, Math.min(size.z / 2 + far, p.z));
    p.y = Math.min(p.y, 2 * diagonal);
    this.aim();
    const turned = this.turned;
    this.turned = false;
    return Boolean(pushed || turned || this.speed.length() > 0);
  }

  aim() {
    const way = new Vector3(Math.sin(this.yaw) * Math.cos(this.pitch), Math.sin(this.pitch),
      -Math.cos(this.yaw) * Math.cos(this.pitch));
    this.view.camera.lookAt(way.add(this.view.camera.position));
  }

  listen() {
    const { canvas } = this.view;
    let last = null;
    canvas.addEventListener("pointerdown", (event) => {
      if (this.glide && this.mode === "orbit") this.stopGlide();
      if (this.mode !== "fly" || last) return;
      last = event;
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", (event) => {
      if (this.mode !== "fly" || last?.pointerId !== event.pointerId) return;
      if (this.glide) this.stopGlide();
      const turn = this.view.camera.fov * Math.PI / 180 / canvas.clientHeight * 1.3;
      this.yaw -= (event.clientX - last.clientX) * turn;
      this.pitch = Math.max(-1.5, Math.min(1.5, this.pitch + (event.clientY - last.clientY) * turn));
      this.turned = true;
      last = event;
    });
    for (const name of ["pointerup", "pointercancel"]) {
      canvas.addEventListener(name, (event) => {
        if (last?.pointerId === event.pointerId) last = null;
      });
    }
    canvas.addEventListener("wheel", (event) => {
      if (this.mode !== "fly") return;
      event.preventDefault();
      this.pace = Math.max(0.15, Math.min(6, this.pace * Math.exp(-event.deltaY * 0.0012)));
      this.paceChanged?.();
    }, { passive: false });
  }

  press(key, down) {
    if (down) {
      if (this.glide && this.mode !== "tour") this.stopGlide();
      this.keys.add(key);
    } else {
      this.keys.delete(key);
    }
  }

  // ---- The guided flight ----

  // Places worth a visit: what stands highest above the ground around it, well apart.
  findStops() {
    const { surface, edges, size, map } = this.view;
    const [wide, tall] = [12, 12];
    const blocks = [];
    for (let i = 0; i < tall; i++) {
      for (let j = 0; j < wide; j++) {
        const [r0, r1] = [i, i + 1].map((v) => Math.floor((v * surface.rows) / tall));
        const [c0, c1] = [j, j + 1].map((v) => Math.floor((v * surface.columns) / wide));
        let best = null;
        let lowest = Infinity;
        for (let r = r0; r < r1; r++) {
          for (let c = c0; c < c1; c++) {
            const h = surface.heights[r * surface.columns + c];
            if (h < lowest) lowest = h;
            if (!best || h > best.height) best = Number.isNaN(h) ? best : { height: h, r, c };
          }
        }
        if (!best) continue;
        const [x, z] = [(edges.across[best.c] + edges.across[best.c + 1]) / 2,
          (edges.down[best.r] + edges.down[best.r + 1]) / 2];
        const border = Math.min(x / size.x, 1 - x / size.x, z / size.z, 1 - z / size.z);
        blocks.push({ ...best, x: x - size.x / 2, z: z - size.z / 2,
          rank: (best.height - lowest) * map.lift * (border < 0.08 ? 0.5 : 1) });
      }
    }
    blocks.sort((a, b) => b.rank - a.rank);
    const stops = [];
    for (const block of blocks) {
      if (stops.length === 4) break;
      if (stops.every((s) => Math.hypot(s.x - block.x, s.z - block.z)
        > 0.26 * this.view.diagonal)) stops.push(block);
    }
    // Around the middle, clockwise from the south, where the overview stands.
    const turn = (s) => (Math.atan2(-s.x, s.z) + 2 * Math.PI) % (2 * Math.PI);
    return stops.sort((a, b) => turn(a) - turn(b));
  }

  // The whole flight, worked out ahead: 30 places per second, high enough over everything below.
  planTour() {
    const { view, eye } = this;
    const { diagonal } = view;
    const stops = this.findStops();
    const start = this.overview;
    const knots = [{ at: start.position, to: start.target, time: 0 }];
    let time = 0;
    stops.forEach((stop, i) => {
      const top = view.levelToScene(stop.height);
      const to = new Vector3(stop.x, top * 0.7, stop.z);
      const from = knots.at(-1).at;
      const angle = Math.atan2(from.x - stop.x, from.z - stop.z);
      const away = Math.max(0.13 * diagonal, 1.3 * top);
      // Come in, pass half way around, and leave with the stop still in view.
      for (const [turn, wait] of [[0.35, i ? 5 : 5.5], [1.25, 3.2], [2.1, 3.2]]) {
        time += wait;
        const at = new Vector3(stop.x + away * Math.sin(angle + turn), top * 0.75 + 0.05 * diagonal,
          stop.z + away * Math.cos(angle + turn));
        knots.push({ at, to, time, stop: i });
      }
    });
    time += 6;
    knots.push({ at: start.position, to: start.target, time });

    const count = Math.max(2, Math.round(time * 30));
    const path = Array.from({ length: count + 1 }, (_, i) => along(knots, (i / count) * time));
    // Height: over the highest thing around each place, then smooth, and never lower again.
    const wide = 0.035 * diagonal;
    const need = path.map(({ at }) => view.highestNear(at.x, at.z, wide) + Math.max(eye * 2,
      0.02 * diagonal));
    const reach = 45;
    const highest = need.map((_, i) => Math.max(...need.slice(Math.max(0, i - reach),
      i + reach + 1)));
    let heights = path.map(({ at }, i) => Math.max(at.y, highest[i]));
    for (let round = 0; round < 3; round++) heights = average(heights, reach / 3 | 0);
    path.forEach(({ at }, i) => { at.y = Math.max(heights[i], need[i]); });
    const looks = ["x", "y", "z"].map((k) => average(path.map(({ to }) => to[k]), 24));
    path.forEach((step, i) => { step.to = new Vector3(...looks.map((l) => l[i])); });
    for (const stop of stops) {
      stop.pixel = view.pixelOf(stop);
      stop.above = this.heightAbove(stop.pixel.row, stop.pixel.column);
    }
    this.tour = { path, stops, knots, seconds: time, time: 0, playing: false };
  }

  startTour() {
    this.planTour();
    const { position, target } = { position: this.tour.path[0].at, target: this.tour.path[0].to };
    this.glideTo({ position, target }, 1.2);
    this.tour.playing = !this.calm(); // then it waits for the play button
  }

  // The stop that is in view now, or null on the way.
  get stopNow() {
    if (!this.tour || this.mode !== "tour") return null;
    const { knots, time, stops } = this.tour;
    for (let i = 0; i < stops.length; i++) {
      const own = knots.filter((k) => k.stop === i);
      if (time > own[0].time - 1.5 && time < own.at(-1).time + 0.8) return { ...stops[i], index: i };
    }
    return null;
  }

  seekTour(time) {
    this.stopGlide();
    this.tour.time = Math.max(0, Math.min(this.tour.seconds, time));
    this.standOnTour();
  }

  standOnTour() {
    const { path, time, seconds } = this.tour;
    const at = Math.min(path.length - 1.000001, (time / seconds) * (path.length - 1));
    const [i, part] = [Math.floor(at), at % 1];
    this.view.camera.position.lerpVectors(path[i].at, path[i + 1].at, part);
    this.target.lerpVectors(path[i].to, path[i + 1].to, part);
    this.look();
    this.stayAbove();
  }

  moveTour(dt) {
    const { tour } = this;
    if (!tour.playing) return false;
    tour.time = Math.min(tour.seconds, tour.time + dt);
    if (tour.time >= tour.seconds) tour.playing = false;
    this.standOnTour();
    return true;
  }
}

// A smooth curve through the knots (Catmull and Rom), at one moment.
function along(knots, time) {
  let i = knots.findIndex((k) => k.time > time) - 1;
  if (i < 0) i = knots.length - 2;
  const [a, b, c, d] = [knots[Math.max(0, i - 1)], knots[i], knots[i + 1],
    knots[Math.min(knots.length - 1, i + 2)]];
  const t = Math.min(1, (time - b.time) / (c.time - b.time));
  const curve = (k) => {
    // Speeds from the neighbours, so that uneven waits do not make the curve swing out.
    const v0 = a === b ? 0 : ((c.at[k] - a.at[k]) / (c.time - a.time)) * (c.time - b.time);
    const v1 = c === d ? 0 : ((d.at[k] - b.at[k]) / (d.time - b.time)) * (c.time - b.time);
    return (2 * t ** 3 - 3 * t ** 2 + 1) * b.at[k] + (t ** 3 - 2 * t ** 2 + t) * v0
      + (-2 * t ** 3 + 3 * t ** 2) * c.at[k] + (t ** 3 - t ** 2) * v1;
  };
  const turn = ease(t);
  return { at: new Vector3(curve("x"), curve("y"), curve("z")),
    to: new Vector3(...["x", "y", "z"].map((k) => mix(b.to[k], c.to[k], turn))) };
}

function average(values, reach) {
  return values.map((_, i) => {
    const part = values.slice(Math.max(0, i - reach), i + reach + 1);
    return part.reduce((a, b) => a + b, 0) / part.length;
  });
}
