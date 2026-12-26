// What the model looks like in each step. Nothing here knows how it is drawn or what the page says.

const smooth = (x) => x * x * (3 - 2 * x);
export const between = (a, b, x) => a + (b - a) * x;
export const part = (x, from, to) => smooth(Math.min(1, Math.max(0, (x - from) / (to - from))));

// Colours: 0 photo, 1 what the encoder sees, 2 height, 3 kinds, 4 difference from the laser.
// lift: share of the height above ground. ground: share of the terrain. gap: how high the sheet
// floats, in widths of the photo. solid: 0 a thin sheet, 1 a block of earth.
// turn, tilt: camera in degrees. close: 1 fits the free area, more is nearer.
const BASE = { paint: 0, lift: 0, ground: 0, gap: 0, solid: 0, blocks: 0, sunk: 0, shade: 0, pins: 0,
  laser: 0, look: [0, 0] };

const STEPS = {
  result: { ...BASE, lift: 1, ground: 1, solid: 1, shade: 1, turn: -22, tilt: 30, close: 1.12 },
  photo: { ...BASE, turn: 0, tilt: 74, close: 1 },
  look: { ...BASE, paint: 1, turn: -8, tilt: 62, close: 1, scan: true },
  heights: { ...BASE, paint: 2, lift: 1, shade: 1, turn: -20, tilt: 33, close: 1.12 },
  kinds: { ...BASE, paint: 3, lift: 1, shade: 1, pins: 1, turn: -12, tilt: 44, close: 1.06 },
  terrain: { ...BASE, paint: 2, lift: 1, shade: 1, gap: 0.34, blocks: 1, turn: 14, tilt: 18, close: 1.04 },
  joined: { ...BASE, paint: 2, lift: 1, ground: 1, solid: 1, shade: 1, blocks: 1, sunk: 1, turn: 22,
    tilt: 30, close: 1.12 },
  draped: { ...BASE, lift: 1, ground: 1, solid: 1, shade: 1, blocks: 1, sunk: 1, turn: 44, tilt: 15,
    close: 1.8 },
  check: { ...BASE, lift: 1, ground: 1, solid: 1, shade: 1, blocks: 1, sunk: 1, laser: 1, turn: 18,
    tilt: 38, close: 1.08 },
};

export function stepsFor(about) {
  const names = ["result", "photo", "look", "heights"];
  if (about.layers.kinds) names.push("kinds");
  if (about.layers.blocks) names.push("terrain", "joined");
  names.push("draped");
  if (about.layers.laser) names.push("check");
  return names;
}

// `at` counts steps: 2.5 is half way from the third step to the fourth.
export function viewAt(names, at) {
  const last = names.length - 1;
  const place = Math.min(last, Math.max(0, at));
  const i = Math.min(Math.max(0, last - 1), Math.floor(place));
  const x = place - i;
  const [a, b] = [STEPS[names[i]], STEPS[names[Math.min(last, i + 1)]]];
  const e = part(x, 0, 1);
  const view = { paint: [a.paint, b.paint], lift: [a.lift, b.lift], ground: [a.ground, b.ground],
    wave: x, scan: b.scan ? 1 : 0, look: [0, 1].map((k) => between(a.look[k], b.look[k], e)) };
  for (const key of ["turn", "tilt", "close", "shade"]) view[key] = between(a[key], b[key], e);
  // The camera goes first, then the sheet lifts off, then the blocks grow. Joining goes backwards.
  const joining = b.sunk > a.sunk;
  view.gap = between(a.gap, b.gap, joining ? part(x, 0.05, 0.6) : part(x, 0.1, 0.65));
  view.solid = between(a.solid, b.solid, joining ? part(x, 0.35, 0.75) : e);
  view.blocks = between(a.blocks, b.blocks, part(x, 0.3, 1));
  view.sunk = between(a.sunk, b.sunk, part(x, 0.45, 0.85));
  view.pins = between(a.pins, b.pins, b.pins > a.pins ? part(x, 0.75, 1) : part(x, 0, 0.25));
  view.laser = between(a.laser, b.laser, part(x, 0.35, 1));
  view.window = b.scan && x > 0.001 && x < 0.999 ? x : null;
  view.name = names[Math.round(place)];
  return view;
}
