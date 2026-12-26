// Where something wide could land or stand: circles of level ground without a step in them.
// Nothing in this file knows how the places are drawn.
//
// The heights are first averaged over cells of about a metre, because the noise of single pixels
// would look like a slope. A cell is level when neither its slope nor a step inside it is too
// large. The distance from every level cell to the nearest one that is not gives the widest circle
// around it, so a change of the width is only a comparison.

const CELL = 1; // metres
const MOST = 600_000; // cells: larger scenes get larger cells
const STEP = 0.3; // metres of height inside one cell, on top of the slope
const RAISED = 2; // metres above most of its surroundings: a roof
const LOOK = 3; // cells beyond the border of a level piece, where its surroundings are read
const OFF_GROUND = 1; // metres, for heights that count from the ground
const FAR = 1e20;

export class Landing {
  // `pixel` is the size of a pixel, down and across. `aboveGround` is for heights that count from
  // the ground, where everything high is a roof or a crown.
  constructor(layer, pixel, { aboveGround = false } = {}) {
    Object.assign(this, { layer, pixel, aboveGround });
    const area = layer.rows * layer.columns * pixel[0] * pixel[1];
    const goal = Math.max(CELL, Math.sqrt(area / MOST));
    this.per = pixel.map((side) => Math.max(1, Math.round(goal / side)));
    this.cell = pixel.map((side, i) => side * this.per[i]);
    this.rows = Math.floor(layer.rows / this.per[0]);
    this.columns = Math.floor(layer.columns / this.per[1]);
    this.average();
  }

  average() {
    const { layer, per: [tall, wide], rows, columns } = this;
    this.mean = new Float32Array(rows * columns);
    this.range = new Float32Array(rows * columns);
    for (let r = 0, i = 0; r < rows; r++) {
      for (let c = 0; c < columns; c++, i++) {
        let [sum, low, high] = [0, Infinity, -Infinity];
        for (let y = r * tall; y < (r + 1) * tall; y++) {
          for (let x = c * wide; x < (c + 1) * wide; x++) {
            const height = layer.at(y, x); // one gap makes the whole cell unknown
            sum += height;
            if (height < low) low = height;
            if (height > high) high = height;
          }
        }
        this.mean[i] = sum / (tall * wide);
        this.range[i] = high - low;
      }
    }
  }

  // Finds the widest circle around every cell for a slope in degrees.
  allow(degrees) {
    const { rows, columns, cell: [down, across], mean } = this;
    const most = Math.tan((degrees * Math.PI) / 180) + 1e-3; // stored heights are rounded
    const level = new Uint8Array(rows * columns);
    const inCell = STEP + most * Math.hypot(down, across);
    for (let r = 0, i = 0; r < rows; r++) {
      for (let c = 0; c < columns; c++, i++) {
        const own = mean[i];
        if (Number.isNaN(own) || this.range[i] > inCell) continue;
        if (this.aboveGround && own > OFF_GROUND) continue;
        const [n, s] = [r ? columns : 0, r < rows - 1 ? columns : 0];
        const [w, e] = [c ? 1 : 0, c < columns - 1 ? 1 : 0];
        if (!n || !s || !w || !e) { // at the edge only one side is known
          const east = (mean[i + e] - mean[i - w]) / (across * (e + w || 1));
          const south = (mean[i + s] - mean[i - n]) / (down * ((s + n) / columns || 1));
          level[i] = Math.hypot(east, south) <= most ? 1 : 0;
          continue;
        }
        const [a, b, d] = [mean[i - n - 1], mean[i - n], mean[i - n + 1]];
        const [f, g, h] = [mean[i + s - 1], mean[i + s], mean[i + s + 1]];
        const east = (d + 2 * mean[i + 1] + h - a - 2 * mean[i - 1] - f) / (8 * across);
        const south = (f + 2 * g + h - a - 2 * b - d) / (8 * down);
        level[i] = Math.hypot(east, south) <= most ? 1 : 0; // false beside a gap, too
      }
    }
    this.removeRoofs(level);
    const squared = distances(level, rows, columns, down, across, 0);
    this.radius = new Float32Array(rows * columns);
    const half = Math.min(down, across) / 2;
    for (let r = 0, i = 0; r < rows; r++) {
      const edge = (Math.min(r, rows - 1 - r) + 0.5) * down;
      for (let c = 0; c < columns; c++, i++) {
        if (!level[i]) continue;
        const side = (Math.min(c, columns - 1 - c) + 0.5) * across;
        this.radius[i] = Math.min(Math.sqrt(squared[i]) - half, edge, side);
      }
    }
  }

  // A level piece that stands above most of what lies around it is a roof.
  removeRoofs(level) {
    const { rows, columns, mean } = this;
    const { names, count } = pieces(level, rows, columns);
    const [seen, drops] = [new Uint32Array(count), new Uint32Array(count)];
    for (let r = 0, i = 0; r < rows; r++) {
      for (let c = 0; c < columns; c++, i++) {
        if (!level[i]) continue;
        for (const [y, x] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
          const [r1, c1] = [r + y, c + x];
          if (r1 < 0 || c1 < 0 || r1 >= rows || c1 >= columns) continue;
          if (names[r1 * columns + c1] === names[i]) continue; // not at the border
          const [r2, c2] = [r + y * LOOK, c + x * LOOK];
          if (r2 < 0 || c2 < 0 || r2 >= rows || c2 >= columns) continue;
          const around = mean[r2 * columns + c2];
          if (Number.isNaN(around)) continue;
          seen[names[i]]++;
          if (mean[i] - around > RAISED) drops[names[i]]++;
        }
      }
    }
    for (let i = 0; i < level.length; i++) {
      if (level[i] && drops[names[i]] > 0.5 * seen[names[i]]) level[i] = 0;
    }
  }

  // All places for a circle of this width in metres, but not those that hold a pixel of `without`.
  at(width, without = []) {
    const { rows, columns, radius, cell: [down, across], per } = this;
    const outside = new Uint8Array(rows * columns);
    let any = false;
    for (let i = 0; i < outside.length; i++) {
      outside[i] = radius[i] * 2 >= width ? 0 : 1;
      any ||= !outside[i];
    }
    const covered = new Uint8Array(rows * columns);
    const places = [];
    const gone = new Set(); // numbers of the places that are left out
    let [cells, widest, names] = [0, 0, null];
    if (any) {
      // Everything that some fitting circle covers.
      const near = distances(outside, rows, columns, down, across, 0);
      const reach = (width / 2) ** 2;
      for (let i = 0; i < covered.length; i++) {
        if (near[i] <= reach) covered[i] = 1;
      }
      let count;
      ({ names, count } = pieces(covered, rows, columns));
      for (const { row, column } of without) {
        const i = this.cellOf(row, column);
        if (i >= 0 && covered[i]) gone.add(names[i]);
      }
      const best = new Int32Array(count).fill(-1);
      for (let i = 0; i < covered.length; i++) {
        if (covered[i] && (best[names[i]] < 0 || radius[i] > radius[best[names[i]]])) {
          best[names[i]] = i;
        }
      }
      for (const [name, i] of best.entries()) {
        if (gone.has(name)) continue;
        places.push({ width: 2 * radius[i],
          row: Math.floor((Math.floor(i / columns) + 0.5) * per[0]),
          column: Math.floor(((i % columns) + 0.5) * per[1]) });
      }
      places.sort((a, b) => b.width - a.width);
    }
    for (let i = 0; i < covered.length; i++) {
      if (covered[i] && gone.has(names[i])) covered[i] = 0;
      else if (radius[i] > widest) widest = radius[i];
      cells += covered[i];
    }
    const { layer, pixel } = this;
    const area = cells * down * across;
    return { places, covered, widest: 2 * widest, area,
      share: area / (layer.rows * layer.columns * pixel[0] * pixel[1]) };
  }

  // The number of the cell that holds a pixel, or -1 at the end of the map, where none is whole.
  cellOf(row, column) {
    const [r, c] = [Math.floor(row / this.per[0]), Math.floor(column / this.per[1])];
    return r < this.rows && c < this.columns ? r * this.columns + c : -1;
  }

  // The widest circle around one pixel in metres, 0 where nothing can land.
  widestAt(row, column) {
    const i = this.cellOf(row, column);
    return i < 0 ? 0 : 2 * this.radius[i];
  }

  // Whether a pixel belongs to one of the places that `at` found.
  isPlace(found, row, column) {
    const i = this.cellOf(row, column);
    return i >= 0 && found.covered[i] === 1;
  }
}

// Numbers the pieces of cells that are not 0 and hang together side by side.
function pieces(cells, rows, columns) {
  const names = new Int32Array(cells.length).fill(-1);
  const waiting = new Int32Array(cells.length);
  let count = 0;
  for (let start = 0; start < cells.length; start++) {
    if (!cells[start] || names[start] >= 0) continue;
    let waits = 1;
    waiting[0] = start;
    names[start] = count;
    while (waits) {
      const i = waiting[--waits];
      const c = i % columns;
      const visit = (k) => {
        if (cells[k] && names[k] < 0) { names[k] = count; waiting[waits++] = k; }
      };
      if (c) visit(i - 1);
      if (c < columns - 1) visit(i + 1);
      if (i >= columns) visit(i - columns);
      if (i < (rows - 1) * columns) visit(i + columns);
    }
    count++;
  }
  return { names, count };
}

// Squared distance in metres from each cell to the nearest one that holds `goal` (Felzenszwalb and
// Huttenlocher 2012, "Distance transforms of sampled functions": first along columns, then rows).
function distances(cells, rows, columns, down, across, goal) {
  const found = new Float64Array(cells.length);
  for (let i = 0; i < cells.length; i++) found[i] = cells[i] === goal ? 0 : FAR;
  const longest = Math.max(rows, columns);
  const [line, low, border] = [new Float64Array(longest), new Int32Array(longest),
    new Float64Array(longest + 1)];
  const pass = (start, skip, count, size) => {
    const square = size * size;
    for (let q = 0; q < count; q++) line[q] = found[start + q * skip];
    let k = 0;
    low[0] = 0;
    [border[0], border[1]] = [-Infinity, Infinity];
    for (let q = 1; q < count; q++) {
      let at;
      do {
        const v = low[k];
        at = ((line[q] - line[v]) / square + q * q - v * v) / (2 * (q - v));
      } while (at <= border[k] && k-- > 0);
      low[++k] = q;
      [border[k], border[k + 1]] = [at, Infinity];
    }
    for (let q = 0, j = 0; q < count; q++) {
      while (border[j + 1] < q) j++;
      found[start + q * skip] = line[low[j]] + square * (q - low[j]) ** 2;
    }
  };
  for (let c = 0; c < columns; c++) pass(c, columns, rows, down);
  for (let r = 0; r < rows; r++) pass(r * columns, 1, columns, across);
  return found;
}
