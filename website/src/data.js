// Reads what website/export.py wrote: every layer is an intermediate result of the program.

async function inflated(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// Two planes, high and low bytes, of whole numbers. With `delta` each number is the step from its
// neighbour on the left.
export function numbersOf(planes, { shape: [, rows, columns], delta }) {
  const count = rows * columns;
  const numbers = new Uint16Array(count);
  for (let r = 0, i = 0; r < rows; r++) {
    for (let c = 0, sum = 0; c < columns; c++, i++) {
      const number = (planes[i] << 8) | planes[count + i];
      numbers[i] = sum = delta ? sum + number : number; // kept modulo 65536
    }
  }
  return numbers;
}

// 0 is "no height here".
export function heightsOf(planes, where) {
  const heights = Float32Array.from(numbersOf(planes, where), (number) => (number
    ? where.low + (number - 1) * where.step : NaN));
  return { heights, rows: where.shape[1], columns: where.shape[2] };
}

// Tries again when the line breaks. `pause` in milliseconds, longer each time.
export async function patient(job, pause = 700, times = 4) {
  for (let i = 1; ; i++) {
    try { return await job(); } catch (error) {
      if (i === times) throw error;
      await new Promise((done) => { setTimeout(done, pause * i); });
    }
  }
}

// The files of a scene, still packed. `told` hears how many bytes have come. `small`: for phones.
export async function fetchScene(name, { told = () => {}, small = false, pause } = {}) {
  const get = async (file) => {
    const answer = await fetch(`scenes/${name}/${file}`);
    if (!answer.ok) throw new Error(`${name}/${file} could not be loaded (${answer.status})`);
    return answer;
  };
  const bytes = async (file) => {
    const parts = [];
    let come = 0;
    try {
      for (const reader = (await get(file)).body.getReader(); ;) {
        const { done, value } = await reader.read();
        if (done) return new Blob(parts);
        parts.push(value);
        come += value.length;
        told(value.length);
      }
    } catch (error) {
      told(-come);
      throw error;
    }
  };
  const about = await patient(async () => (await get("scene.json")).json(), pause);
  const kind = small && about.phone ? "phone" : about.light ? "light" : null;
  told(0, about[kind]?.bytes);
  const [packed, photo] = await Promise.all((kind ? [`${kind}.bin`, `${kind}.webp`] : ["layers.bin", "photo.webp"])
    .map((file) => patient(() => bytes(file), pause)));
  return { about, where: about[kind]?.layers ?? about.layers, packed, photo, halved: kind === "phone" };
}

export async function unpack({ where, packed }) {
  const buffer = await packed.arrayBuffer();
  const layers = {};
  await Promise.all(Object.entries(where).map(async ([key, at]) => {
    const planes = await inflated(new Uint8Array(buffer, at.from, at.bytes));
    layers[key] = "low" in at ? heightsOf(planes, at) : { planes, shape: at.shape };
  }));
  return layers;
}

// Every second row and column, for phones.
export function halved({ heights, rows, columns }) {
  const [r2, c2] = [rows >> 1, columns >> 1];
  const small = new Float32Array(r2 * c2);
  for (let r = 0, i = 0; r < r2; r++) {
    for (let c = 0; c < c2; c++) small[i++] = heights[2 * r * columns + 2 * c];
  }
  return { heights: small, rows: r2, columns: c2 };
}

// For each cell the first window that covers it, from 0 (first) to 1 (after the last).
export function scanOrder(windows, size = 128) {
  const order = new Float32Array(size * size).fill(1);
  windows.forEach(([left, top, right, bottom], k) => {
    for (let r = 0; r < size; r++) {
      const y = (r + 0.5) / size;
      if (y < top || y > bottom) continue;
      for (let c = 0; c < size; c++) {
        const x = (c + 0.5) / size;
        if (x < left || x > right) continue;
        // Inside a window the colours run from left to right.
        const place = (k + 0.85 * (x - left) / (right - left)) / windows.length;
        const i = r * size + c;
        if (place < order[i]) order[i] = place;
      }
    }
  });
  return order;
}
