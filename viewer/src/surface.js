// From a height map to "tops and walls".
//
// Every pixel is a small tile that lies at its own height. Where neighbours agree they share
// their corners, so roofs and hills are smooth. Where the height jumps, the corner is split and
// an upright wall fills the gap. So the photo is never stretched over a wall, and every edge of
// every tile is closed by a neighbour or by a wall: there are no holes.

const CHUNK = 128; // tiles along the side of a piece that is drawn or skipped as a whole
const MOST_WALLS = 900000; // keeps a noisy map from filling the memory

class Grower {
  constructor(Kind, size, start) {
    Object.assign(this, { Kind, size, count: 0, data: new Kind(size * start) });
  }

  // Makes room for `more` items and gives back the place of the first.
  room(more) {
    const first = this.count;
    this.count += more;
    if (this.count * this.size > this.data.length) {
      const larger = new this.Kind(Math.ceil(this.count * 1.5) * this.size);
      larger.set(this.data);
      this.data = larger;
    }
    return first;
  }

  done() {
    return this.data.slice(0, this.count * this.size);
  }
}

// One height for each tile: the middle pixel of the pixels it covers. An average would blur edges.
export function tilesOf(layer, factor) {
  const [rows, columns] = [Math.ceil(layer.rows / factor), Math.ceil(layer.columns / factor)];
  const heights = new Float32Array(rows * columns);
  for (let r = 0, i = 0; r < rows; r++) {
    const row = Math.min(layer.rows - 1, r * factor + (factor >> 1));
    for (let c = 0; c < columns; c++) {
      heights[i++] = layer.at(row, Math.min(layer.columns - 1, c * factor + (factor >> 1)));
    }
  }
  return { heights, rows, columns };
}

// The largest value within `times` tiles in a square, or the smallest for sign -1. Running maxima
// from both ends of each stretch make the cost the same for every width (van Herk 1992).
function spread(source, rows, columns, times, sign) {
  const wide = 2 * times + 1;
  let from = new Float32Array(source.length);
  for (let i = 0; i < from.length; i++) {
    from[i] = Number.isNaN(source[i]) ? -Infinity : source[i] * sign;
  }
  for (const [lines, along] of [[rows, columns], [columns, rows]]) {
    const to = new Float32Array(from.length); // turned on its side, so both rounds read along rows
    const size = Math.ceil((along + 2 * times) / wide) * wide;
    const line = new Float32Array(size).fill(-Infinity);
    const ahead = new Float32Array(size);
    const behind = new Float32Array(size);
    for (let n = 0; n < lines; n++) {
      for (let k = 0; k < along; k++) line[k + times] = from[n * along + k];
      for (let start = 0; start < size; start += wide) {
        let best = -Infinity;
        for (let k = start; k < start + wide; k++) {
          if (line[k] > best) best = line[k];
          ahead[k] = best;
        }
        best = -Infinity;
        for (let k = start + wide - 1; k >= start; k--) {
          if (line[k] > best) best = line[k];
          behind[k] = best;
        }
      }
      for (let k = 0; k < along; k++) {
        const a = behind[k];
        const b = ahead[k + wide - 1];
        to[k * lines + n] = a > b ? a : b;
      }
    }
    from = to;
  }
  for (let i = 0; i < from.length; i++) from[i] = from[i] === -Infinity ? NaN : from[i] * sign;
  return from;
}

// Average of a square around each tile. Missing tiles take no part.
export function blurred(source, rows, columns, radius) {
  const sums = new Float64Array((rows + 1) * (columns + 1));
  const counts = new Uint32Array(sums.length);
  const wide = columns + 1;
  for (let r = 0; r < rows; r++) {
    let sum = 0;
    let count = 0;
    for (let c = 0; c < columns; c++) {
      const value = source[r * columns + c];
      if (!Number.isNaN(value)) { sum += value; count++; }
      sums[(r + 1) * wide + c + 1] = sums[r * wide + c + 1] + sum;
      counts[(r + 1) * wide + c + 1] = counts[r * wide + c + 1] + count;
    }
  }
  const result = new Float32Array(source.length);
  for (let r = 0; r < rows; r++) {
    const [top, bottom] = [Math.max(0, r - radius) * wide, Math.min(rows, r + radius + 1) * wide];
    for (let c = 0; c < columns; c++) {
      const left = Math.max(0, c - radius);
      const right = Math.min(columns, c + radius + 1);
      const count = counts[bottom + right] - counts[top + right] - counts[bottom + left]
        + counts[top + left];
      result[r * columns + c] = count ? (sums[bottom + right] - sums[top + right]
        - sums[bottom + left] + sums[top + left]) / count : NaN;
    }
  }
  return result;
}

// Predicted maps draw a roof edge as a slope several pixels wide, and measured maps have ragged
// edges, where single pixels lie half way. For the picture only, every tile on such a slope moves to
// the upper or the lower side, whichever is nearer. The slope becomes one step at its middle, which
// is where the edge most likely is. `reach` is the longest slope that counts as an edge.
export function sharpened(tiles, down, across, { steep = 0.8, reach = 2.7 } = {}) {
  const { heights, rows, columns } = tiles;
  const side = Math.min(down, across);
  const wide = Math.min(12, Math.round(reach / side));
  if (wide < 2) return tiles; // the pixels are too large to show the slope of an edge
  const calm = blurred(heights, rows, columns, 1);
  const isSteep = new Float32Array(heights.length);
  for (let r = 0, i = 0; r < rows; r++) {
    for (let c = 0; c < columns; c++, i++) {
      const east = calm[c < columns - 1 ? i + 1 : i] - calm[c ? i - 1 : i];
      const south = calm[r < rows - 1 ? i + columns : i] - calm[r ? i - columns : i];
      isSteep[i] = Math.hypot(east / (2 * across), south / (2 * down)) > steep ? 1 : 0;
    }
  }
  const moving = spread(isSteep, rows, columns, 1, 1); // the foot and the edge join in
  const smooth = blurred(heights, rows, columns, Math.max(1, Math.round(1 / side)));
  const middle = Math.max(2, Math.round(wide * 0.75));
  const lowest = spread(smooth, rows, columns, middle, -1);
  const highest = spread(smooth, rows, columns, middle, 1);
  const [upper, lower] = [new Float32Array(heights.length), new Float32Array(heights.length)];
  for (let i = 0; i < heights.length; i++) {
    const high = smooth[i] > (lowest[i] + highest[i]) / 2;
    upper[i] = high ? heights[i] : NaN;
    lower[i] = high ? NaN : heights[i];
  }
  const tops = spread(upper, rows, columns, wide, 1);
  const feet = spread(lower, rows, columns, wide, -1);
  const result = new Float32Array(heights);
  for (let i = 0; i < heights.length; i++) {
    if (moving[i] && !Number.isNaN(heights[i])) {
      result[i] = Number.isNaN(upper[i]) ? feet[i] : tops[i];
    }
  }
  return { heights: result, rows, columns };
}

export class Surface {
  // `edges` gives the place of the tile borders in metres, `floor` the level of the ground plate.
  constructor(tiles, edges, jump, floor) {
    Object.assign(this, tiles, { edges, floor });
    for (this.jump = jump; ; this.jump *= 1.5) { // only a very noisy map needs a second round
      this.makeCorners();
      if (this.makeFaces()) break;
    }
  }

  // The corner heights. `corners` holds four of them per tile: north-west, north-east, south-west
  // and south-east. Tiles that agree hold the same corner.
  makeCorners() {
    const { heights, rows, columns, jump } = this;
    const cells = new Grower(Uint16Array, 2, (rows + 1) * (columns + 1) * 1.2 | 0);
    const levels = new Grower(Float32Array, 1, (rows + 1) * (columns + 1) * 1.2 | 0);
    const corners = this.corners = new Uint32Array(rows * columns * 4);
    const [tile, value, group] = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
    const slot = [3, 2, 0, 1]; // which corner this is for the tiles NW, NE, SE, SW of it
    for (let r = 0; r <= rows; r++) {
      for (let c = 0; c <= columns; c++) {
        const here = r * columns + c;
        tile[0] = r && c ? here - columns - 1 : -1;
        tile[1] = r && c < columns ? here - columns : -1;
        tile[2] = r < rows && c < columns ? here : -1;
        tile[3] = r < rows && c ? here - 1 : -1;
        for (let k = 0; k < 4; k++) {
          value[k] = tile[k] < 0 ? NaN : heights[tile[k]];
          group[k] = k;
        }
        const first = value[0];
        if (Math.abs(first - value[1]) <= jump && Math.abs(value[1] - value[2]) <= jump
          && Math.abs(value[2] - value[3]) <= jump) { // nearly always: all four agree
          const corner = levels.room(1);
          cells.room(1);
          levels.data[corner] = (first + value[1] + value[2] + value[3]) / 4;
          cells.data[2 * corner] = c;
          cells.data[2 * corner + 1] = r;
          for (let k = 0; k < 4; k++) corners[4 * tile[k] + slot[k]] = corner;
          continue;
        }
        // Around the corner, neighbours that agree join one group.
        for (let k = 0; k < 4; k++) {
          const next = (k + 1) % 4;
          if (Math.abs(value[k] - value[next]) <= jump) { // false for NaN
            const [keep, drop] = [group[k], group[next]];
            for (let j = 0; j < 4; j++) if (group[j] === drop) group[j] = keep;
          }
        }
        for (let k = 0; k < 4; k++) {
          if (group[k] !== k && group.indexOf(group[k]) !== k) continue;
          let [sum, count] = [0, 0];
          for (let j = 0; j < 4; j++) {
            if (group[j] === group[k] && value[j] === value[j]) { sum += value[j]; count++; }
          }
          if (!count) continue;
          const corner = levels.room(1);
          cells.room(1);
          levels.data[corner] = sum / count;
          cells.data[2 * corner] = c;
          cells.data[2 * corner + 1] = r;
          for (let j = 0; j < 4; j++) {
            if (group[j] === group[k] && value[j] === value[j]) {
              corners[4 * tile[j] + slot[j]] = corner;
            }
          }
        }
      }
    }
    this.cells = cells.done();
    this.levels = levels.done();
  }

  makeFaces() {
    const { heights, rows, columns, corners, levels, floor } = this;
    // Empty tiles keep six zeros: nothing to draw.
    const faces = this.faces = new Uint32Array(rows * columns * 6);
    this.pieces = [];
    this.wallPlaces = new Grower(Float32Array, 4, 40000); // column, row, height, height above foot
    this.wallKinds = new Grower(Uint8Array, 4, 40000); // side it faces, and 1 for a cut edge
    this.wallFaces = new Grower(Uint32Array, 1, 60000);
    this.placeOf = new Uint32Array(rows * columns); // tile to its first number in `faces`
    let place = 0;
    for (let top = 0; top < rows; top += CHUNK) {
      for (let left = 0; left < columns; left += CHUNK) {
        const [bottom, right] = [Math.min(rows, top + CHUNK), Math.min(columns, left + CHUNK)];
        const piece = { top, left, bottom, right, low: floor, high: floor, first: place,
          firstWall: this.wallFaces.count };
        for (let r = top; r < bottom; r++) {
          for (let c = left; c < right; c++) {
            const tile = r * columns + c;
            this.placeOf[tile] = place;
            const known = !Number.isNaN(heights[tile]);
            if (known) {
              const nw = corners[4 * tile];
              const ne = corners[4 * tile + 1];
              const sw = corners[4 * tile + 2];
              const se = corners[4 * tile + 3];
              piece.high = Math.max(piece.high, levels[nw], levels[ne], levels[sw], levels[se]);
              // Fold along the diagonal with the smaller step: it follows ridges and gutters.
              const fold = Math.abs(levels[nw] - levels[se]) < Math.abs(levels[ne] - levels[sw]);
              faces[place] = nw;
              faces[place + 1] = sw;
              faces[place + 2] = fold ? se : ne;
              faces[place + 3] = fold ? nw : ne;
              faces[place + 4] = fold ? se : sw;
              faces[place + 5] = fold ? ne : se;
            }
            place += 6;
            this.edge(r, c, c ? tile - 1 : -1, tile, true);
            this.edge(r, c, r ? tile - columns : -1, tile, false);
            if (c === columns - 1) this.edge(r, c + 1, tile, -1, true);
            if (r === rows - 1) this.edge(r + 1, c, tile, -1, false);
          }
        }
        piece.count = place - piece.first;
        piece.wallCount = this.wallFaces.count - piece.firstWall;
        this.pieces.push(piece);
        if (this.wallFaces.count > MOST_WALLS * 6) return false;
      }
    }
    for (const name of ["wallPlaces", "wallKinds", "wallFaces"]) this[name] = this[name].done();
    return true;
  }

  // The border between tile `a` (west or north) and tile `b`. -1 is outside.
  // This runs two million times for a large photo, so it makes no small arrays.
  edge(row, column, a, b, upright) {
    const { corners, heights, levels, floor } = this;
    const hasA = a >= 0 && !Number.isNaN(heights[a]);
    const hasB = b >= 0 && !Number.isNaN(heights[b]);
    if (!hasA && !hasB) return;
    let [a0, a1, b0, b1] = [floor, floor, floor, floor];
    const endOfB = upright ? 2 : 1;
    if (hasA) {
      const i = corners[4 * a + (upright ? 1 : 2)];
      const j = corners[4 * a + 3];
      if (hasB && i === corners[4 * b] && j === corners[4 * b + endOfB]) return; // joined
      a0 = levels[i];
      a1 = levels[j];
    }
    if (hasB) {
      b0 = levels[corners[4 * b]];
      b1 = levels[corners[4 * b + endOfB]];
    }
    const endC = upright ? column : column + 1;
    const endR = upright ? row + 1 : row;
    const cut = hasA && hasB ? 0 : 1;
    const sideA = upright ? 1 : 2; // where the wall faces if a is higher, and if b is
    const sideB = upright ? 3 : 0;
    if (a0 >= b0 && a1 >= b1) this.wall(column, row, endC, endR, a0, a1, b0, b1, sideA, cut);
    else if (a0 <= b0 && a1 <= b1) {
      this.wall(column, row, endC, endR, b0, b1, a0, a1, sideB, cut);
    } else { // the borders cross: two triangles that look to opposite sides
      const t = (a0 - b0) / (a0 - b0 - a1 + b1);
      const [middleC, middleR] = [column + (endC - column) * t, row + (endR - row) * t];
      const level = a0 + (a1 - a0) * t;
      const [first, second] = a0 > b0 ? [sideA, sideB] : [sideB, sideA];
      this.wall(column, row, middleC, middleR, Math.max(a0, b0), level, Math.min(a0, b0), level,
        first, cut);
      this.wall(middleC, middleR, endC, endR, level, Math.max(a1, b1), level, Math.min(a1, b1),
        second, cut);
    }
  }

  // An upright quad from one border point to the next. Sides: 0 north, 1 east, 2 south, 3 west.
  wall(c0, r0, c1, r1, top0, top1, foot0, foot1, side, cut) {
    if (top0 === foot0 && top1 === foot1) return;
    const p = this.wallPlaces.room(4);
    this.wallKinds.room(4);
    const places = this.wallPlaces.data;
    const kinds = this.wallKinds.data;
    for (let i = 0; i < 4; i++) {
      const [far, low] = [i & 1, i > 1];
      const at = 4 * (p + i);
      places[at] = far ? c1 : c0;
      places[at + 1] = far ? r1 : r0;
      places[at + 2] = far ? (low ? foot1 : top1) : (low ? foot0 : top0);
      places[at + 3] = low ? 0 : (far ? top1 - foot1 : top0 - foot0);
      kinds[at] = side;
      kinds[at + 1] = cut;
    }
    const at = this.wallFaces.room(6);
    const faces = this.wallFaces.data;
    const turned = side === 2 || side === 3 ? 1 : 0; // the front is where the corners run left
    faces[at] = p;
    faces[at + 1] = turned ? p + 2 : p + 1;
    faces[at + 2] = turned ? p + 1 : p + 2;
    faces[at + 3] = turned ? p + 1 : p + 2;
    faces[at + 4] = turned ? p + 2 : p + 1;
    faces[at + 5] = p + 3;
  }

  tileAt(x, z) {
    return [indexOf(this.edges.down, z), indexOf(this.edges.across, x)];
  }

  // The highest corner of a tile, or the floor.
  top(row, column) {
    const tile = row * this.columns + column;
    if (row < 0 || column < 0 || row >= this.rows || column >= this.columns
      || Number.isNaN(this.heights[tile])) return this.floor;
    const i = 4 * tile;
    return Math.max(this.levels[this.corners[i]], this.levels[this.corners[i + 1]],
      this.levels[this.corners[i + 2]], this.levels[this.corners[i + 3]]);
  }

  // The highest thing within `radius` metres. Moving cameras stay above this.
  highestNear(x, z, radius) {
    const [r0, c0] = this.tileAt(x - radius, z - radius);
    const [r1, c1] = this.tileAt(x + radius, z + radius);
    let best = this.floor;
    for (let r = Math.max(0, r0); r <= Math.min(this.rows - 1, r1); r++) {
      for (let c = Math.max(0, c0); c <= Math.min(this.columns - 1, c1); c++) {
        best = Math.max(best, this.top(r, c));
      }
    }
    return best;
  }

  // The first thing a ray meets. Places are metres from the north-west corner; heights are map
  // heights, so the caller removes the exaggeration first. Walks from tile to tile.
  hit(origin, ray) {
    const { across, down } = this.edges;
    let [enter, leave] = [0, Infinity];
    for (const [k, size] of [[0, across.at(-1)], [2, down.at(-1)]]) {
      if (Math.abs(ray[k]) < 1e-12) {
        if (origin[k] < 0 || origin[k] > size) return null;
        continue;
      }
      const [a, b] = [-origin[k] / ray[k], (size - origin[k]) / ray[k]];
      [enter, leave] = [Math.max(enter, Math.min(a, b)), Math.min(leave, Math.max(a, b))];
    }
    if (enter >= leave) return null;
    const inside = enter + Math.min(leave - enter, 1) * 1e-9;
    let row = Math.min(this.rows - 1, Math.max(0, indexOf(down, origin[2] + ray[2] * inside)));
    let column = Math.min(this.columns - 1,
      Math.max(0, indexOf(across, origin[0] + ray[0] * inside)));
    const [stepR, stepC] = [Math.sign(ray[2]), Math.sign(ray[0])];
    let side = null; // the border the ray came through
    for (let t = enter; ;) {
      const nextC = stepC ? (across[column + (stepC > 0)] - origin[0]) / ray[0] : Infinity;
      const nextR = stepR ? (down[row + (stepR > 0)] - origin[2]) / ray[2] : Infinity;
      const next = Math.min(nextC, nextR);
      const found = this.hitTile(row, column, origin, ray, t, next, side);
      if (found) return found;
      t = next;
      if (nextC < nextR) { column += stepC; side = "column"; } else { row += stepR; side = "row"; }
      if (row < 0 || column < 0 || row >= this.rows || column >= this.columns
        || !Number.isFinite(t)) return null;
    }
  }

  hitTile(row, column, origin, ray, from, to, side) {
    const tile = row * this.columns + column;
    const at = (t, wall) => ({ row, column, wall,
      place: [origin[0] + ray[0] * t, origin[1] + ray[1] * t, origin[2] + ray[2] * t] });
    if (Number.isNaN(this.heights[tile])) {
      const t = (this.floor - origin[1]) / ray[1];
      return ray[1] < 0 && t >= from && t <= to ? at(t, false) : null;
    }
    const lowest = Math.min(origin[1] + ray[1] * from, origin[1] + ray[1] * to);
    if (lowest > this.top(row, column)) return null;
    // Below the edge on entry: the ray ran into the wall under it.
    const [x, z] = [origin[0] + ray[0] * from, origin[2] + ray[2] * from];
    if (origin[1] + ray[1] * from < this.levelIn(row, column, x, z) - 1e-6) {
      return at(from, side !== null || from > 0);
    }
    const first = this.placeOf[tile];
    let best = Infinity;
    for (const k of [first, first + 3]) {
      const t = this.hitTriangle(k, origin, ray);
      if (t >= from - 1e-6 && t < best) best = t;
    }
    if (best <= to + 1e-6) return at(best, false);
    return null;
  }

  corner(k) {
    const i = this.faces[k];
    return [this.edges.across[this.cells[2 * i]], this.levels[i],
      this.edges.down[this.cells[2 * i + 1]]];
  }

  hitTriangle(k, origin, ray) { // Moeller and Trumbore 1997
    const [a, b, c] = [this.corner(k), this.corner(k + 1), this.corner(k + 2)];
    const [e, f] = [minus(b, a), minus(c, a)];
    const p = cross(ray, f);
    const size = dot(e, p);
    if (Math.abs(size) < 1e-14) return Infinity;
    const s = minus(origin, a);
    const u = dot(s, p) / size;
    const q = cross(s, e);
    const v = dot(ray, q) / size;
    return u < -1e-6 || v < -1e-6 || u + v > 1 + 1e-6 ? Infinity : dot(f, q) / size;
  }

  // The height of the drawn tile at a place on it.
  levelIn(row, column, x, z) {
    const first = this.placeOf[row * this.columns + column];
    for (const k of [first, first + 3]) {
      const [a, b, c] = [this.corner(k), this.corner(k + 1), this.corner(k + 2)];
      const area = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2]);
      const u = ((b[2] - c[2]) * (x - c[0]) + (c[0] - b[0]) * (z - c[2])) / area;
      const v = ((c[2] - a[2]) * (x - c[0]) + (a[0] - c[0]) * (z - c[2])) / area;
      if (u >= -1e-4 && v >= -1e-4 && u + v <= 1 + 1e-4) {
        return u * a[1] + v * b[1] + (1 - u - v) * c[1];
      }
    }
    return this.top(row, column);
  }
}

// Which step of a rising list holds the value. All steps but the last are equally long.
function indexOf(edges, value) {
  if (value >= edges.at(-1)) return value === edges.at(-1) ? edges.length - 2 : edges.length - 1;
  return Math.min(edges.length - 2, Math.floor(value / edges[1]));
}

const minus = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0]];
