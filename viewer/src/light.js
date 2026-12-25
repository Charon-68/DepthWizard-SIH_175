// Light that follows from the heights: the direction each tile faces, and cast shadows.

import { blurred } from "./surface.js";

export const SUN_HEIGHT = 42; // degrees above the horizon

// Horizontal part of the direction to the sun, in tiles, and metres that light falls per step.
// 0 degrees is the top of the photo and the angle grows clockwise.
export function sunVector(degrees) {
  const [turn, up] = [(degrees * Math.PI) / 180, (SUN_HEIGHT * Math.PI) / 180];
  return [Math.sin(turn) * Math.cos(up), Math.sin(up), -Math.cos(turn) * Math.cos(up)];
}

// For every tile, the height up to which it lies in shadow. A point higher than that sees the sun,
// so the same map also puts the right part of a wall in shadow.
// Light is followed from row to row away from the sun, so a slider can move it in real time.
export function shadowCeiling(tiles, down, across, degrees, raise, floor) {
  const { heights, rows, columns } = tiles;
  const sun = sunVector(degrees);
  const ceiling = new Float32Array(heights.length).fill(floor);
  // Steps along the axis the sun is closer to, and slides along the other.
  const byRow = Math.abs(sun[2]) / down >= Math.abs(sun[0]) / across;
  const [lines, length] = byRow ? [rows, columns] : [columns, rows];
  const [lineStep, itemStep] = byRow ? [columns, 1] : [1, columns];
  const [main, side] = byRow ? [sun[2] / down, sun[0] / across] : [sun[0] / across, sun[2] / down];
  const slide = side / Math.abs(main); // tiles to the side per line, towards the sun
  const fall = sun[1] / Math.abs(main) / raise; // map metres the light sinks per line
  const whole = Math.floor(slide);
  const part = slide - whole;
  const towards = Math.sign(main); // the sun is in this direction, so start there
  const start = towards > 0 ? lines - 2 : 1;
  const level = (i) => {
    const h = heights[i];
    return h > ceiling[i] ? h : ceiling[i]; // NaN gives the ceiling
  };
  for (let line = start; line >= 0 && line < lines; line -= towards) {
    const before = (line + towards) * lineStep;
    for (let k = 0; k < length; k++) {
      const [a, b] = [k + whole, k + whole + 1];
      const first = a >= 0 && a < length ? level(before + a * itemStep) : floor;
      const second = b >= 0 && b < length ? level(before + b * itemStep) : floor;
      const light = first * (1 - part) + second * part - fall;
      if (light > floor) ceiling[line * lineStep + k * itemStep] = light;
    }
  }
  return ceiling;
}

// Rise per metre to the east and to the south for every tile, from its own corners. So a roof edge
// is not mistaken for a slope.
export function facing(surface) {
  const { rows, columns, corners, levels, heights, edges } = surface;
  const result = new Float32Array(rows * columns * 2);
  for (let r = 0, i = 0; r < rows; r++) {
    const down = edges.down[r + 1] - edges.down[r];
    for (let c = 0; c < columns; c++, i++) {
      if (Number.isNaN(heights[i])) continue;
      const across = edges.across[c + 1] - edges.across[c];
      const nw = levels[corners[4 * i]];
      const ne = levels[corners[4 * i + 1]];
      const sw = levels[corners[4 * i + 2]];
      const se = levels[corners[4 * i + 3]];
      result[2 * i] = (ne + se - nw - sw) / (2 * across);
      result[2 * i + 1] = (sw + se - nw - ne) / (2 * down);
    }
  }
  return result;
}

// Downhill over a few metres: the way a wall looks. Tiles make every wall a staircase of sides that
// look north, east, south or west, and light on those would show as stripes.
export function outward(tiles, down, across) {
  const { heights, rows, columns } = tiles;
  const wide = Math.max(1, Math.min(6, Math.round(1.2 / Math.min(down, across))));
  const calm = blurred(blurred(heights, rows, columns, wide), rows, columns, wide);
  const result = new Float32Array(rows * columns * 2);
  for (let r = 0, i = 0; r < rows; r++) {
    for (let c = 0; c < columns; c++, i++) {
      const east = (calm[c ? i - 1 : i] - calm[c < columns - 1 ? i + 1 : i]) / across;
      const south = (calm[r ? i - columns : i] - calm[r < rows - 1 ? i + columns : i]) / down;
      const length = Math.sqrt(east * east + south * south);
      if (!(length > 1e-6)) continue; // flat, or beside a gap
      result[2 * i] = east / length;
      result[2 * i + 1] = south / length;
    }
  }
  return result;
}
