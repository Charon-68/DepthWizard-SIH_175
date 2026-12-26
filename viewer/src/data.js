// Heights as they were given: decoding them, and every number that is read from them.
// Nothing in this file knows how the scene is drawn, so drawing can never change a reading.

export const NO_DATA = 65535;

function bytesOf(text) {
  // Piece by piece: one call for a large photo would need a very long string twice.
  const clean = text.trim();
  const padding = clean.endsWith("==") ? 2 : clean.endsWith("=") ? 1 : 0;
  const bytes = new Uint8Array((clean.length / 4) * 3 - padding);
  const piece = 4 * 65536;
  for (let from = 0, to = 0; from < clean.length; from += piece) {
    const part = atob(clean.slice(from, from + piece));
    for (let i = 0; i < part.length; i++) bytes[to++] = part.charCodeAt(i);
  }
  return bytes;
}

async function unpacked(bytes, columns) {
  // Large photos: zlib over the high bytes, then the low bytes, of the steps along each row.
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  const planes = new Uint8Array(await new Response(stream).arrayBuffer());
  const count = planes.length / 2;
  const codes = new Uint16Array(count);
  for (let i = 0; i < count; i++) {
    const step = (planes[i] << 8) | planes[count + i];
    codes[i] = i % columns ? codes[i - 1] + step : step;
  }
  return codes;
}

export async function decodeLayer(text, about, shape) {
  const [rows, columns] = shape;
  const bytes = bytesOf(text);
  let codes;
  if (about.packed) {
    codes = await unpacked(bytes, columns);
  } else {
    codes = new Uint16Array(bytes.length / 2);
    for (let i = 0; i < codes.length; i++) codes[i] = bytes[2 * i] | (bytes[2 * i + 1] << 8);
  }
  if (codes.length !== rows * columns) throw new Error(`The heights of ${about.name} are cut off`);
  return new Layer(about.name, codes, rows, columns, about.offset, about.step);
}

export class Layer {
  constructor(name, codes, rows, columns, offset, step) {
    Object.assign(this, { name, codes, rows, columns, offset, step });
    let least = NO_DATA;
    for (let i = 0; i < codes.length; i++) if (codes[i] < least) least = codes[i];
    this.lowest = offset + step * least;
  }

  // The height of one pixel, or NaN where there is no data or no pixel.
  at(row, column) {
    if (row < 0 || column < 0 || row >= this.rows || column >= this.columns) return NaN;
    const code = this.codes[row * this.columns + column];
    return code === NO_DATA ? NaN : this.offset + this.step * code;
  }

  // Slope from the eight pixels around, as GIS programs do it (Horn 1981). Rise over run.
  steepness(row, column, down, across) {
    const middle = this.at(row, column);
    if (Number.isNaN(middle)) return NaN;
    const a = this.near(row - 1, column - 1, middle);
    const b = this.near(row - 1, column, middle);
    const c = this.near(row - 1, column + 1, middle);
    const d = this.near(row, column - 1, middle);
    const f = this.near(row, column + 1, middle);
    const g = this.near(row + 1, column - 1, middle);
    const h = this.near(row + 1, column, middle);
    const i = this.near(row + 1, column + 1, middle);
    const east = (c + 2 * f + i - a - 2 * d - g) / (8 * across);
    const south = (g + 2 * h + i - a - 2 * b - c) / (8 * down);
    return Math.sqrt(east * east + south * south);
  }

  near(row, column, otherwise) {
    const value = this.at(row, column);
    return value === value ? value : otherwise;
  }

  // The level of the ground at a point, seen from the low places around it.
  // Eight directions each give one low pixel. A plane through them also works on a hillside,
  // where the lowest pixel around would lie far down the slope.
  groundNear(row, column, down, across, reach) {
    const low = [];
    const [tall, wide] = [Math.ceil(reach / down), Math.ceil(reach / across)];
    const skip = Math.max(1, Math.floor(Math.max(tall, wide) / 40));
    const sectors = Array.from({ length: 8 }, () => []);
    for (let r = -tall; r <= tall; r += skip) {
      for (let c = -wide; c <= wide; c += skip) {
        const [south, east] = [r * down, c * across];
        if (south * south + east * east > reach * reach) continue;
        const height = this.at(row + r, column + c);
        if (Number.isNaN(height)) continue;
        const turn = Math.floor((Math.atan2(south, east) / Math.PI + 1) * 4) % 8;
        sectors[turn].push([height, south, east]);
      }
    }
    for (const sector of sectors) {
      if (!sector.length) continue;
      sector.sort((a, b) => a[0] - b[0]);
      low.push(sector[Math.floor(sector.length * 0.05)]); // not the very lowest: it may be a fault
    }
    if (low.length < 3) return low.length ? Math.min(...low.map((p) => p[0])) : NaN;
    const level = planeAt(low);
    // The plane may not leave the range of the points that carry it.
    const heights = low.map((p) => p[0]);
    return Math.min(Math.max(level, Math.min(...heights)), Math.max(...heights));
  }

  // Heights below a straight line between two points, given in pixels with fractions.
  profile(from, to, most = 800) {
    const length = Math.hypot(to[0] - from[0], to[1] - from[1]);
    const count = Math.max(2, Math.min(most, Math.ceil(length) + 1));
    return Array.from({ length: count }, (_, i) => {
      const t = i / (count - 1);
      return this.at(Math.floor(from[0] + (to[0] - from[0]) * t),
        Math.floor(from[1] + (to[1] - from[1]) * t));
    });
  }

  // Values that hold most of the heights between them, from a sample of the pixels.
  range(low, high) {
    const skip = Math.max(1, Math.floor(this.codes.length / 200000));
    const sample = [];
    for (let i = 0; i < this.codes.length; i += skip) {
      if (this.codes[i] !== NO_DATA) sample.push(this.codes[i]);
    }
    sample.sort((a, b) => a - b);
    const pick = (share) => this.offset + this.step
      * sample[Math.min(sample.length - 1, Math.round(share * (sample.length - 1)))];
    return [pick(low), pick(high)];
  }
}

// Least squares plane through [height, south, east], read at the origin.
function planeAt(points) {
  const m = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
  for (const [height, south, east] of points) {
    const line = [1, south, east];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) m[i][j] += line[i] * line[j];
      m[i][3] += line[i] * height;
    }
  }
  const determinant = (a, b, c) => m[0][a] * (m[1][b] * m[2][c] - m[1][c] * m[2][b])
    - m[0][b] * (m[1][a] * m[2][c] - m[1][c] * m[2][a])
    + m[0][c] * (m[1][a] * m[2][b] - m[1][b] * m[2][a]);
  const whole = determinant(0, 1, 2);
  if (Math.abs(whole) < 1e-6) return Math.min(...points.map((p) => p[0]));
  return determinant(3, 1, 2) / whole;
}

// How wrong the difference of two heights probably is, when the errors of the two have nothing to do
// with each other. Neighbours tend to be wrong in the same way, and then it is less.
export function doubtOfDifference(a, b) {
  return Number.isFinite(a) && Number.isFinite(b) ? Math.hypot(a, b) : null;
}

export function scoreText(name, value, known) {
  if (typeof value !== "number") return value ?? "not known";
  if (name === "pixels") return value.toLocaleString("en");
  return value.toFixed(2) + (known && ["RMSE", "MAE", "bias", "RMSE without bias"].includes(name)
    ? " m" : "");
}
