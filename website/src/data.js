// Reads what website/export.py wrote: every layer is an intermediate result of the program.

async function inflated(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// Two planes, high and low bytes, of whole numbers. 0 is "no height here".
export function heightsOf(planes, { shape: [, rows, columns], low, step }) {
  const count = rows * columns;
  const heights = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const number = (planes[i] << 8) | planes[count + i];
    heights[i] = number ? low + (number - 1) * step : NaN;
  }
  return { heights, rows, columns };
}

export async function loadScene(name, base = "scenes/") {
  const get = async (file) => {
    const answer = await fetch(`${base}${name}/${file}`);
    if (!answer.ok) throw new Error(`${name}/${file} could not be loaded (${answer.status})`);
    return answer;
  };
  const about = await (await get("scene.json")).json();
  const [packed, photo] = await Promise.all([
    get("layers.bin").then((answer) => answer.arrayBuffer()),
    get("photo.webp").then((answer) => answer.blob())
      .then((blob) => createImageBitmap(blob, { imageOrientation: "none" })),
  ]);
  const layers = {};
  await Promise.all(Object.entries(about.layers).map(async ([key, where]) => {
    const planes = await inflated(new Uint8Array(packed, where.from, where.bytes));
    layers[key] = "low" in where ? heightsOf(planes, where) : { planes, shape: where.shape };
  }));
  return { name, about, photo, layers };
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
