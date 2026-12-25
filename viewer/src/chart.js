// The height profile below a measured line, as SVG.

const SPACE = { left: 40, right: 10, top: 8, bottom: 32 };
const HIGH = 150;

const svg = (name, attributes, parent) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  parent?.append(node);
  return node;
};

// Round numbers that divide a range into about `count` parts.
export function ticks(low, high, count) {
  const rough = (high - low) / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((v) => v * power).find((v) => v >= rough * 0.999);
  const first = Math.ceil(low / step - 1e-9);
  const last = Math.floor(high / step + 1e-9);
  return Array.from({ length: Math.max(0, last - first + 1) },
    (_, i) => Number(((first + i) * step).toPrecision(12)));
}

// `series` is a list of { name, colour, dash, values }. `hovered` gets a share of the length, or
// null when the pointer leaves.
export function drawProfile(box, { series, length, unit, text, hovered }) {
  box.replaceChildren();
  const width = Math.max(260, box.clientWidth);
  const [w, h] = [width - SPACE.left - SPACE.right, HIGH - SPACE.top - SPACE.bottom];
  const all = series.flatMap((s) => s.values).filter(Number.isFinite);
  if (!all.length) {
    box.textContent = "No heights along this line.";
    return;
  }
  let [low, high] = [Math.min(...all), Math.max(...all)];
  const least = unit ? 2 : (high - low || 1) * 0.1; // a flat street should look flat
  if (high - low < least) [low, high] = [low - least / 2, high + least / 2];
  const margin = (high - low) * 0.06;
  [low, high] = [low - margin, high + margin];
  const x = (t) => SPACE.left + t * w;
  const y = (v) => SPACE.top + (1 - (v - low) / (high - low)) * h;

  const names = document.createElement("div");
  names.className = "legend";
  const numbers = series.map(({ name, colour }) => {
    const item = document.createElement("span");
    const key = document.createElement("i");
    key.style.background = colour;
    const value = document.createElement("b");
    item.append(key, name, value);
    names.append(item);
    return value;
  });

  const chart = svg("svg", { viewBox: `0 0 ${width} ${HIGH}`, role: "img",
    "aria-label": `Height profile over ${text.distance(length)}, from ${text.height(low + margin)} `
      + `to ${text.height(high - margin)}` });
  for (const v of ticks(low, high, 4)) {
    svg("line", { class: "grid", x1: SPACE.left, x2: x(1), y1: y(v), y2: y(v) }, chart);
    svg("text", { x: SPACE.left - 6, y: y(v) + 4, "text-anchor": "end" }, chart).textContent = v;
  }
  const along = ticks(0, length, 4);
  for (const v of along) {
    svg("text", { x: x(v / length), y: HIGH - SPACE.bottom + 15, "text-anchor": "middle" }, chart)
      .textContent = v;
  }
  svg("text", { x: x(0.5), y: HIGH - 2, "text-anchor": "middle" }, chart).textContent
    = unit ? "distance and height in metres" : "distance in pixels, height without a unit";
  series.toReversed().forEach(({ colour, values }) => {
    let path = "";
    values.forEach((v, i) => {
      if (!Number.isFinite(v)) return;
      const start = i === 0 || !Number.isFinite(values[i - 1]);
      path += `${start ? "M" : "L"}${x(i / (values.length - 1)).toFixed(1)} ${y(v).toFixed(1)}`;
    });
    svg("path", { class: "series", d: path, stroke: colour }, chart);
  });
  const cursor = svg("line", { stroke: "currentColor", y1: SPACE.top, y2: SPACE.top + h,
    visibility: "hidden" }, chart);
  const read = (share) => {
    cursor.setAttribute("visibility", share === null ? "hidden" : "visible");
    if (share !== null) cursor.setAttribute("x1", x(share));
    if (share !== null) cursor.setAttribute("x2", x(share));
    series.forEach(({ values }, i) => {
      numbers[i].textContent = share === null ? ""
        : text.height(values[Math.round(share * (values.length - 1))]);
    });
    hovered(share);
  };
  chart.addEventListener("pointermove", (event) => {
    const area = chart.getBoundingClientRect();
    const place = ((event.clientX - area.left) / area.width) * width;
    read(Math.min(1, Math.max(0, (place - SPACE.left) / w)));
  });
  chart.addEventListener("pointerleave", () => read(null));
  box.append(names, chart);
}

// The lines of a profile as a table for other programs. Without a scale it says so, because a
// column of bare numbers would be taken for metres.
export function profileTable(series, length, known) {
  const count = series[0].values.length;
  const lines = [[`distance (${known ? "metres" : "pixels"})`, ...series.map((s) => `${s.name} (${
    known ? "metres" : "relative height without a unit"})`)]];
  for (let i = 0; i < count; i++) {
    lines.push([((length * i) / (count - 1)).toFixed(3), ...series.map(({ values }) =>
      (Number.isNaN(values[i]) ? "" : known ? values[i].toFixed(3) : values[i].toPrecision(6)))]);
  }
  return lines.map((line) => line.join(",")).join("\n");
}
