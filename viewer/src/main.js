// The page: reads the data that Python put in, builds the scene and wires up the controls.
// Everything that can change is kept in `state`, so a test or another page can look at it.

import { drawProfile, profileTable, ticks } from "./chart.js";
import { gradient } from "./colours.js";
import { decodeLayer, doubtOfDifference } from "./data.js";
import { Flood, lowestEdge } from "./flood.js";
import { Landing } from "./landing.js";
import { Navigator } from "./navigate.js";
import { View } from "./scene.js";

const $ = (id) => document.getElementById(id);
const COLOURS = { photo: "Photo", height: "Height", slope: "Slope", difference: "Difference",
  uncertainty: "Uncertainty" };
const STEEPEST = 60; // degrees at the end of the slope colours
const SMALL = matchMedia("(max-width: 860px)");
const CALM = matchMedia("(prefers-reduced-motion: reduce)");
const DARK = matchMedia("(prefers-color-scheme: dark)");
const FINGER = matchMedia("(pointer: coarse)");
const CLICK = FINGER.matches ? "Tap" : "Click";

const about = JSON.parse($("data").textContent);
const known = about.pixel !== null;
const state = { layer: "Estimate", colours: "photo", mode: "orbit", exaggeration: 1, sun: 315,
  sharp: true, theme: null, reading: null, measuring: false, line: [], along: null, tabbed: false,
  flooding: false, water: null, landing: false,
  wanted: { width: 30, slope: 5 }, leftOut: [] };
let map = null;
let flood = null; // where the water gets to, on the layer that is shown
let landing = null; // where something could land, on the layer that is shown
let found = null; // the places that are wide enough
let view = null;
let camera = null; // the navigator, which owns every movement
let changed = true; // the picture has to be drawn again

// ---- Numbers as text ----

const signed = (text) => text.replace("-", "\u2212");
const missing = (v) => v === null || v === undefined || Number.isNaN(v);
function heightText(v) {
  if (missing(v)) return "no data";
  const text = known ? v.toFixed(1) : v.toPrecision(3);
  return signed(text === "-0.0" ? "0.0" : text) + (known ? " m" : "");
}
const changeText = (v) => (missing(v) ? "no data" : (v > 0 ? "+" : "") + heightText(v));
function distanceText(v) {
  if (!known) return `${v.toFixed(0)} pixels`;
  return v < 1000 ? `${v.toFixed(1)} m` : `${(v / 1000).toFixed(2)} km`;
}
function slopeText(rise) {
  if (missing(rise)) return "no data";
  return known ? `${((Math.atan(rise) * 180) / Math.PI).toFixed(0)}°`
    : `${rise.toPrecision(2)} per pixel`;
}
function areaText(v) {
  if (!known) return `${v.toFixed(0)} pixels`;
  return v < 10000 ? `${v.toFixed(0)} m²` : `${(v / 10000).toFixed(2)} ha`;
}
const shareText = (v) => (v > 0 && v < 0.0005 ? "under 0.1%" : v < 1 && v > 0.9995 ? "over 99.9%"
  : `${(100 * v).toFixed(1)}%`);
const heightName = () => (!known ? "Relative height, without a unit"
  : about.absolute ? `Height above ${about.datum || "the zero level"}` : "Height above ground");

// ---- The map: all numbers, no picture ----

async function readLayer(mark, layer) {
  const holder = $(`heights-${mark}`);
  const numbers = await decodeLayer(holder.textContent, layer, about.shape);
  holder.remove(); // frees the text, which is larger than the numbers
  return numbers;
}

async function readMap() {
  const layers = [];
  for (const [i, layer] of about.layers.entries()) layers.push(await readLayer(i, layer));
  const spread = about.spread && await readLayer("spread", about.spread);
  const pixel = about.pixel ?? [1, 1];
  const [rows, columns] = about.shape;
  const side = Math.max(rows * pixel[0], columns * pixel[1]);
  const ends = layers.map((layer) => layer.range(0.005, 0.995));
  let [low, high] = [Math.min(...ends.map((e) => e[0])), Math.max(...ends.map((e) => e[1]))];
  if (!(high - low > 1e-6)) [low, high] = [low - 0.5, low + 0.5];
  // Without a scale nobody knows how tall things are next to their width, so the picture uses a
  // height that is easy to look at.
  const lift = known ? 1 : (0.08 * side) / (high - low);
  const lowest = Math.min(...layers.map((layer) => layer.lowest));
  const reference = layers.find((layer) => layer.name === "Reference");
  return { shape: about.shape, pixel, known, layers, lift, reference, spread,
    floor: lowest - (0.012 * side) / lift,
    // A step is a wall when it is taller than 1.5 m and steeper than about 63 degrees.
    jump: ({ down, across }) => (known ? Math.max(1.5, 2 * Math.max(down[1], across[1]))
      : Math.max(2 * down[1], 0.012 * side) / lift),
    slopeShare: (rise) => (Math.atan(rise * lift) * 180) / Math.PI / STEEPEST,
    ranges: { height: [low, high],
      difference: reference ? spanOf((r, c) => layers[0].at(r, c) - reference.at(r, c)) : 1,
      uncertainty: spread ? spanOf((r, c) => spread.at(r, c)) : 1 } };
}

// A round number that holds nearly all sizes of what `at` gives for each pixel.
function spanOf(at) {
  const list = [];
  const [rows, columns] = about.shape;
  const skip = Math.max(1, Math.floor((rows * columns) / 100000));
  for (let i = 0; i < rows * columns; i += skip) {
    const size = Math.abs(at(Math.floor(i / columns), i % columns));
    if (!Number.isNaN(size)) list.push(size);
  }
  if (!list.length) return 1;
  list.sort((a, b) => a - b);
  const span = Math.max(list[Math.floor(list.length * 0.97)], known ? 1 : 1e-9);
  const power = 10 ** Math.floor(Math.log10(span));
  return [1, 2, 5, 10].map((v) => v * power).find((v) => v >= span * 0.999);
}

const layerNow = () => map.layers.find((layer) => layer.name === state.layer);

// Everything that is known about one pixel, from the full map and never from the picture.
function readAt(row, column) {
  const layer = layerNow();
  const orNull = (v) => (Number.isNaN(v) ? null : v);
  const height = layer.at(row, column);
  const reach = known ? Math.max(30, 12 * Math.max(...map.pixel)) : 0.08 * Math.max(...map.shape);
  const rise = layer.steepness(row, column, ...map.pixel);
  const heights = Object.fromEntries(map.layers.map((l) => [l.name, orNull(l.at(row, column))]));
  const [estimate, reference] = [heights.Estimate, heights.Reference];
  return { row, column, layer: layer.name, height: orNull(height), heights,
    aboveGround: Number.isNaN(height) ? null
      : height - layer.groundNear(row, column, ...map.pixel, reach),
    rise: orNull(rise),
    slope: known && !Number.isNaN(rise) ? (Math.atan(rise) * 180) / Math.PI : null,
    difference: missing(estimate) || missing(reference) ? null : estimate - reference,
    doubt: map.spread && layer.name === "Estimate" ? orNull(map.spread.at(row, column)) : null };
}

// ---- Cards ----

function element(tag, text = "", kind = "") {
  const node = document.createElement(tag);
  node.textContent = text; // never as HTML: names and notes come from files
  if (kind) node.className = kind;
  return node;
}

const pairs = (list) => list.flatMap(([name, value]) => [element("dt", name),
  element("dd", value)]);

function closeButton(label, action) {
  const button = element("button", "", "quiet");
  button.type = "button";
  button.innerHTML = '<svg><use href="#i-close"/></svg>';
  button.setAttribute("aria-label", label);
  button.onclick = action;
  return button;
}

function clearReading() {
  state.reading = null;
  showReading();
}

function showReading() {
  const box = $("reading");
  const { reading } = state;
  box.hidden = !reading;
  view?.setPick(reading);
  changed = true;
  if (!reading) return;
  const now = readAt(reading.row, reading.column);
  Object.assign(reading, now);
  const top = element("div", "", "card-top");
  top.append(element("h2", now.layer), closeButton("Close the reading", clearReading));
  box.replaceChildren(top);
  if (now.height === null) {
    box.append(element("p", "There is no height here. The map has a gap at this pixel."));
  } else {
    box.append(element("p", heightText(now.height), "big"), element("p", heightName(), "note"));
  }
  const list = document.createElement("dl");
  const depth = now.height === null || !flood ? [] : [["Water depth",
    depthText(flood.depthAt(now.row, now.column, state.water.level))]];
  // On a phone the card of the water leaves room for little more.
  list.append(...pairs(flood && SMALL.matches ? depth : [
    ...(now.height === null || now.layer === "Elevation model" ? []
      : [["Above the ground nearby", heightText(now.aboveGround)]]),
    ...(now.doubt === null ? [] : [["Probably wrong by about", heightText(now.doubt)]]),
    ...depth,
    ...(now.height === null || !landing ? []
      : [["Level circle around it", circleText(landing.widestAt(now.row, now.column))]]),
    ...(now.height === null ? [] : [["Slope", slopeText(now.rise)]]),
    ...map.layers.filter((l) => l.name !== now.layer)
      .map((l) => [l.name, heightText(now.heights[l.name])]),
    ...(now.difference === null ? [] : [["Estimate minus reference", changeText(now.difference)]]),
    ["Pixel", `row ${now.row}, column ${now.column}`]]));
  box.append(list);
  if (found && landing.isPlace(found, now.row, now.column)) {
    const out = element("button", "Leave this place out, for example water", "link");
    out.type = "button";
    out.onclick = () => leaveOut(now.row, now.column);
    box.append(out);
  }
  if (reading.wall && now.height !== null) {
    box.append(element("p", "This is a wall. The numbers are for the edge above it.", "remark"));
  }
}

function lineNumbers() {
  const [a, b] = state.line;
  const [down, across] = [(b.row - a.row) * map.pixel[0], (b.column - a.column) * map.pixel[1]];
  const distance = Math.hypot(down, across);
  const climb = layerNow().at(b.row, b.column) - layerNow().at(a.row, a.column);
  const doubt = map.spread && state.layer === "Estimate" && !Number.isNaN(climb)
    ? doubtOfDifference(map.spread.at(a.row, a.column), map.spread.at(b.row, b.column)) : null;
  return { distance, climb, doubt, straight: Math.hypot(distance, climb) };
}

const colourOf = (name) => getComputedStyle(document.documentElement).getPropertyValue(
  { Estimate: "--mark", Reference: "--reference" }[name] ?? "--third").trim();

function profiles() {
  const [a, b] = state.line.map((p) => [p.row + 0.5, p.column + 0.5]);
  return map.layers.map((layer) => ({ name: layer.name, values: layer.profile(a, b),
    colour: colourOf(layer.name) }));
}

function showLine() {
  const [a, b] = state.line;
  $("section").hidden = !b;
  view.setLine(a && view.pointOf(a.row, a.column), b && view.pointOf(b.row, b.column));
  changed = true;
  if (!b) return;
  const { distance, climb, doubt, straight } = lineNumbers();
  $("section-numbers").replaceChildren(...pairs([
    ["Distance on the map", distanceText(distance)],
    [`Height difference, ${state.layer.toLowerCase()}`, changeText(climb)],
    ...(doubt === null ? [] : [["Probably wrong by about", heightText(doubt)]]),
    ...(known && !Number.isNaN(straight) ? [["Straight line", distanceText(straight)]] : [])]));
  drawProfile($("chart"), { series: profiles(), length: distance, unit: known,
    text: { height: heightText, distance: distanceText },
    hovered: (share) => {
      state.along = share === null ? null : {
        row: Math.floor(a.row + 0.5 + (b.row - a.row) * share),
        column: Math.floor(a.column + 0.5 + (b.column - a.column) * share) };
      changed = true;
    } });
}

// ---- Water ----

const depthText = (v) => (Number.isNaN(v) ? "dry" : heightText(v));

// The first water: from the lowest place at the edge of the scene, a little higher than that.
function firstWater() {
  const [low, high] = map.ranges.height;
  const { row, column, height } = lowestEdge(layerNow());
  const slider = $("water-level");
  slider.step = known ? 0.1 : (high - low) / 500;
  const least = Math.min(low, ...map.layers.map((layer) => lowestEdge(layer).height));
  slider.min = known ? Math.floor(least * 10) / 10 : least;
  slider.max = known ? Math.ceil(high * 10) / 10 : high;
  slider.value = height + Math.max(known ? 1 : 0, 0.05 * (high - low));
  state.water = { level: Number(slider.value), source: { row, column } };
}

let restTimer = 0;
function showWater() {
  const { level, source } = state.water;
  if (flood?.layer !== layerNow() || flood.source !== source) flood = new Flood(layerNow(), source);
  view.setWater(flood, level);
  const now = flood.at(level, map.pixel);
  const whole = flood.known < layerNow().codes.length ? "known area" : "scene"; // without the gaps
  const why = Number.isNaN(layerNow().at(source.row, source.column)) ? "no height at the source"
    : "the source is dry";
  $("water-title").textContent = `Flood on the ${state.layer.toLowerCase()}`;
  $("water-level").value = level;
  $("water-level").setAttribute("aria-valuetext", heightText(level));
  $("water-text").textContent = heightText(level);
  $("water-numbers").replaceChildren(...pairs([
    ["Flooded area", now.pixels ? areaText(now.area) : `none, ${why}`],
    [`Share of the ${whole}`, shareText(now.share)],
    ["Greatest depth", now.pixels ? heightText(now.deepest) : "none"],
    ["Mean depth", now.pixels ? heightText(now.mean) : "none"]]));
  changed = true;
  // What is read aloud, and a reading beside it, wait until the slider rests.
  clearTimeout(restTimer);
  restTimer = setTimeout(() => {
    if (!state.flooding) return;
    $("water-said").textContent = now.pixels ? `${areaText(now.area)} under water, `
      + `${shareText(now.share)} of the ${whole}, up to ${heightText(now.deepest)} deep.`
      : `Nothing is under water: ${why}.`;
    if (state.reading) showReading();
  }, 400);
}

function setWaterLevel(level) {
  state.water.level = Number(level);
  showWater();
}

function setWaterSource(row, column) {
  if (Number.isNaN(layerNow().at(row, column))) {
    hint("There is no height here, so no water can come from it.", 4);
    return;
  }
  state.water.source = { row, column };
  hint("");
  showWater();
}

function setFlooding(on) {
  if (on && state.measuring) setMeasuring(false);
  if (on && state.landing) setLanding(false);
  state.flooding = on;
  $("flood").setAttribute("aria-pressed", on);
  $("water").hidden = !on;
  $("water-move").checked = true;
  $("view").classList.toggle("placing", on);
  if (on) {
    if (!state.water) firstWater();
    clearReading();
    showWater();
  } else {
    flood = null;
    view.setWater(null);
    showReading();
  }
  hint(on ? `${CLICK} where the water should come from.` : "", 7);
}

// ---- Landing places ----

const circleText = (v) => (v > 0 ? `${v.toFixed(0)} m wide` : "none");

function showPlaces() {
  const { width, slope } = state.wanted;
  if (landing?.layer !== layerNow()) {
    landing = new Landing(layerNow(), map.pixel, { aboveGround: !about.absolute });
  }
  if (landing.slope !== slope) landing.allow(landing.slope = slope);
  found = landing.at(width, state.leftOut);
  view.setPlaces(landing, found.covered);
  $("landing-title").textContent = `Level places on the ${state.layer.toLowerCase()}`;
  $("landing-width").value = width;
  $("landing-width-text").textContent = `${width} m`;
  $("landing-slope").value = slope;
  $("landing-slope-text").textContent = `${slope}°`;
  const count = found.places.length;
  $("landing-numbers").replaceChildren(...pairs([
    ["Places wide enough", `${count || "none"}`],
    ["Share of the scene", shareText(found.share)],
    ["Widest level circle", circleText(found.widest)]]));
  $("landing-back").hidden = !state.leftOut.length;
  changed = true;
  clearTimeout(restTimer);
  restTimer = setTimeout(() => {
    if (!state.landing) return;
    $("landing-said").textContent = `${count || "No"} place${count === 1 ? "" : "s"} for a circle `
      + `of ${width} m. The widest level circle: ${circleText(found.widest)}.`;
    if (state.reading) showReading();
  }, 400);
}

function leaveOut(row, column) {
  state.leftOut.push({ row, column });
  clearReading();
  showPlaces();
}

function setWanted(change) {
  Object.assign(state.wanted, change);
  if (state.landing) showPlaces();
}

function setLanding(on) {
  if (on && !known) return; // without a scale nobody knows how wide anything is
  if (on && state.measuring) setMeasuring(false);
  if (on && state.flooding) setFlooding(false);
  state.landing = on;
  $("land").setAttribute("aria-pressed", on);
  $("landing").hidden = !on;
  if (on) {
    clearReading();
    showPlaces();
  } else {
    landing = found = null;
    view.setPlaces(null);
    showReading();
  }
  hint(on ? `Green stripes mark level ground that is wide enough. ${CLICK} water to leave it out.`
    : "", 9);
}

function save(address, name) {
  const link = document.createElement("a");
  Object.assign(link, { href: address, download: name });
  link.click();
  if (address.startsWith("blob:")) setTimeout(() => URL.revokeObjectURL(address), 10000);
}

function saveLine() {
  const series = profiles();
  if (map.spread) {
    const [a, b] = state.line.map((p) => [p.row + 0.5, p.column + 0.5]);
    series.push({ name: "Probable error of the estimate", values: map.spread.profile(a, b) });
  }
  const text = profileTable(series, lineNumbers().distance, known);
  save(URL.createObjectURL(new Blob([text], { type: "text/csv" })), "profile.csv");
}

function showLegend() {
  const kind = state.colours;
  $("legend").hidden = kind === "photo";
  if (kind === "photo") return;
  let [low, high] = map.ranges.height;
  let title = heightName();
  let marks = ticks(low, high, 4).map((v) => [v, signed(`${v}`) + (known ? " m" : "")]);
  if (kind === "slope") {
    [low, high] = [0, STEEPEST];
    title = known ? "Slope" : "Slope, relative";
    marks = known ? [[0, "0°"], [20, "20°"], [40, "40°"], [60, "60°+"]]
      : [[0, "flat"], [60, "steep"]];
  }
  if (kind === "difference") {
    high = map.ranges.difference;
    low = -high;
    title = "Estimate minus reference";
    const unit = known ? " m" : "";
    marks = [[low, signed(`${low}`) + unit], [0, "0"], [high, `+${high}${unit}`]];
  }
  if (kind === "uncertainty") {
    [low, high] = [0, map.ranges.uncertainty];
    title = "Probable error of the estimate";
    marks = [[0, "0"], [high / 2, `${high / 2} m`], [high, `${high} m+`]];
  }
  $("legend-title").textContent = title;
  $("legend-bar").style.background = gradient(kind);
  $("legend-ticks").replaceChildren(...marks.map(([v, text]) => {
    const mark = element("span", text);
    const share = (v - low) / (high - low);
    mark.style.left = `${share * 100}%`;
    // Labels at the ends stay inside the bar.
    mark.style.transform = `translateX(${share < 0.08 ? 0 : share > 0.92 ? -100 : -50}%)`;
    return mark;
  }));
}

let hintTimer = 0;
function hint(text, seconds = 0) {
  clearTimeout(hintTimer);
  $("hint").textContent = text;
  if (seconds) hintTimer = setTimeout(() => { $("hint").textContent = ""; }, seconds * 1000);
}

// ---- Changes ----

const radio = (group, value) => [...document.querySelectorAll(`#${group} input`)]
  .find((input) => input.value === value);

// Large pixels do not show the slope of a roof edge, so there is nothing to sharpen.
const canSharpen = () => !known || Math.max(view.edges.down[1], view.edges.across[1]) < 1.8;

function setLayer(name) {
  if (!radio("layers", name)) return;
  state.layer = name;
  radio("layers", name).checked = true;
  const sharpen = name !== "Elevation model" && canSharpen();
  $("sharp").closest("label").hidden = $("sharp-note").hidden = !sharpen;
  view.show(name, sharpen && state.sharp);
  if (state.flooding) showWater();
  if (state.landing) showPlaces();
  showReading();
  showLine();
  changed = true;
}

function setColours(kind) {
  if (!radio("modes", kind)) return;
  state.colours = kind;
  radio("modes", kind).checked = true;
  view.colourBy(kind);
  showLegend();
  changed = true;
}

let relightNeeded = false;
function setExaggeration(value) {
  state.exaggeration = view.exaggeration = Number(value);
  $("tall").value = value;
  $("tall-text").textContent = `${Number(value).toFixed(1)} ×`;
  relightNeeded = changed = true;
}

function setSun(value) {
  state.sun = view.degrees = Number(value);
  $("sun").value = value;
  $("sun-text").textContent = ["the top", "the top right", "the right", "the bottom right",
    "the bottom", "the bottom left", "the left", "the top left"][Math.round(value / 45) % 8];
  relightNeeded = changed = true;
}

function setMode(mode, options) {
  state.mode = mode;
  for (const button of document.querySelectorAll("#dock [data-mode]")) {
    button.setAttribute("aria-pressed", button.dataset.mode === mode);
  }
  camera.setMode(mode, options);
  $("tour-bar").hidden = mode !== "tour";
  $("pads").hidden = !(mode === "fly" && (FINGER.matches || SMALL.matches));
  if (mode === "fly") {
    hint(FINGER.matches || SMALL.matches ? "Drag to look around. The buttons move you."
      : "W A S D to move, drag to look, E and Q to rise and sink, scroll for speed.", 7);
  } else if (!state.measuring) hint("");
  changed = true;
}

function setMeasuring(on) {
  if (on && state.flooding) setFlooding(false);
  if (on && state.landing) setLanding(false);
  state.measuring = on;
  $("measure").setAttribute("aria-pressed", on);
  $("view").classList.toggle("measuring", on);
  state.line = [];
  state.along = null;
  showLine();
  if (on) clearReading();
  hint(on ? `${CLICK} where the line should start.` : "");
}

function setTheme(theme) {
  state.theme = theme;
  document.documentElement.dataset.theme = theme;
  $("theme").setAttribute("aria-label", theme === "dark" ? "Use light colours"
    : "Use dark colours");
  if (!view) return;
  const css = getComputedStyle(document.documentElement);
  view.colours(Object.fromEntries(["high", "horizon", "low", "mark"]
    .map((name) => [name, css.getPropertyValue(`--${name}`).trim()])));
  if (state.line.length === 2) showLine();
  changed = true;
}

function setPanel(open) {
  document.body.classList.toggle("wide", !open);
  $("panel-toggle").setAttribute("aria-expanded", open);
}

function touchPixel(found) {
  if (state.flooding && $("water-move").checked) {
    if (found) setWaterSource(found.row, found.column);
    return;
  }
  if (!state.measuring) {
    if (state.mode === "orbit") hint("");
    state.reading = found && { row: found.row, column: found.column, wall: found.wall };
    showReading();
    return;
  }
  if (!found) return;
  const pixel = { row: found.row, column: found.column };
  state.line = state.line.length === 1 ? [state.line[0], pixel] : [pixel];
  if (state.line.length === 1) hint(`${CLICK} where it should end.`);
  else hint(`${CLICK} again for a new line.`, 5);
  showLine();
}

// ---- Drawing ----

const pins = new Map();
function movePins() {
  const wanted = new Map();
  if (state.reading) wanted.set("reading", [state.reading, heightText(state.reading.height)]);
  state.line.forEach((p, i) => wanted.set(`line ${i}`,
    [p, heightText(layerNow().at(p.row, p.column))]));
  if (state.along) wanted.set("along", [state.along, ""]);
  if (state.flooding) {
    const { row, column } = state.water.source;
    wanted.set("source", [{ row, column }, `Source ${heightText(layerNow().at(row, column))}`]);
  }
  found?.places.slice(0, 5).forEach((place, i) => wanted.set(`place ${i}`, [place, circleText(place.width)]));
  const stop = camera.stopNow;
  if (stop) wanted.set("stop", [stop.pixel, heightText(stop.above)]);
  for (const [key, node] of pins) {
    if (!wanted.has(key)) { node.remove(); pins.delete(key); }
  }
  for (const [key, [pixel, text]] of wanted) {
    if (!pins.has(key)) {
      pins.set(key, element("i"));
      pins.get(key).append(element("span"));
      pins.get(key).classList.toggle("found", key.startsWith("place"));
      $("pins").append(pins.get(key));
    }
    const node = pins.get(key);
    const at = view.onScreen(view.pointOf(pixel.row, pixel.column));
    node.style.transform = `translate(${at.x.toFixed(1)}px, ${at.y.toFixed(1)}px)`;
    node.style.visibility = at.ahead ? "visible" : "hidden";
    node.classList.toggle("behind", at.hidden);
    node.firstChild.textContent = text;
    node.firstChild.hidden = !text;
  }
}

function showTour() {
  const { tour } = camera;
  if (state.mode !== "tour" || !tour) return;
  const ended = !tour.playing && tour.time >= tour.seconds;
  $("tour-time").value = (1000 * tour.time) / tour.seconds;
  $("tour-play").querySelector("use").setAttribute("href", tour.playing ? "#i-pause" : "#i-play");
  $("tour-play").setAttribute("aria-label", tour.playing ? "Pause the tour"
    : ended ? "Play the tour again" : "Play the tour");
  const stop = camera.stopNow;
  const text = stop ? `Stop ${stop.index + 1} of ${tour.stops.length}: ${heightText(stop.above)}`
    + " above the ground nearby" : ended ? "End of the tour"
    : tour.playing || tour.time ? "On the way" : "Press play to start";
  if ($("tour-text").textContent !== text) $("tour-text").textContent = text;
}

// Slow computers get a coarser picture while it moves, and the full one when it stands still.
const quality = { share: 1, now: 1, slow: 0, fast: 0, still: 0 };
function resize(share = quality.share) {
  const [width, height] = [$("stage").clientWidth, $("stage").clientHeight];
  if (!width || !height) return;
  quality.now = share;
  view.setSize(width, height, Math.min(2, devicePixelRatio || 1) * share);
  changed = true;
}

function watchSpeed(milliseconds) {
  if (milliseconds > 34) quality.slow++;
  else if (milliseconds < 20) quality.fast++;
  if (quality.slow + quality.fast < 24) return;
  if (quality.slow > 14) quality.share = Math.max(0.45, quality.share * 0.8);
  else if (quality.slow < 2) quality.share = Math.min(1, quality.share * 1.12);
  [quality.slow, quality.fast] = [0, 0];
}

function relight() {
  if (relightNeeded) view.relight();
  relightNeeded = false;
}

// A card on a phone covers the upper part of the window, so the scene glides out of its way.
function makeRoom(passed) {
  let goal = 0;
  if (SMALL.matches) {
    for (const id of ["reading", "section", "water", "landing"]) {
      const { bottom, width } = $(id).getBoundingClientRect(); // 0 when hidden
      if (width < 0.6 * $("stage").clientWidth) continue; // the scene shows beside it
      goal = Math.max(goal, (0.42 * bottom) / $("stage").clientHeight);
    }
  }
  if (Math.abs(goal - view.lower) < 0.001) return;
  const next = view.lower + (goal - view.lower) * (1 - Math.exp(-passed / 90));
  view.lowerBy(CALM.matches || Math.abs(goal - next) < 0.002 ? goal : next);
  changed = true;
}

let last = 0;
function frame(now) {
  requestAnimationFrame(frame);
  if (state.stopped) return;
  const passed = now - last;
  last = now;
  const moving = camera.update(Math.min(0.1, passed / 1000));
  relight();
  makeRoom(passed);
  if (moving) {
    quality.still = 0;
    watchSpeed(passed);
    if (quality.now !== quality.share) resize();
  } else if (quality.now < 1 && ++quality.still > 12) resize(1);
  if (moving || changed) draw();
}

function draw() {
  changed = false;
  view.render();
  movePins();
  showTour();
}

// ---- Controls ----

function choices(box, name, list, chosen, change) {
  for (const { value, swatch, key } of list) {
    const label = element("label", "", "choice");
    const input = Object.assign(document.createElement("input"), { type: "radio", name, value,
      checked: value === chosen });
    input.onchange = () => change(value);
    label.append(input);
    if (swatch) {
      const sample = element("span", "", "swatch");
      sample.style.backgroundImage = swatch;
      label.append(sample);
    }
    label.append(element("span", COLOURS[value] ?? value));
    if (key) label.append(element("kbd", key));
    box.append(label);
  }
}

// A tiny copy of the photo for its button.
function thumbnail() {
  const small = Object.assign(document.createElement("canvas"), { width: 44, height: 28 });
  small.getContext("2d").drawImage($("photo"), 0, 0, 44, 28);
  return `url("${small.toDataURL("image/png")}")`;
}

function wire() {
  const canvas = $("view");
  choices($("layers"), "layer", map.layers.map((layer, i) => ({ value: layer.name,
    key: map.layers.length > 1 && i + 1 })), state.layer, setLayer);
  choices($("modes"), "colours", Object.keys(COLOURS)
    .filter((kind) => (kind !== "difference" || map.reference)
      && (kind !== "uncertainty" || map.spread))
    .map((value) => ({ value, swatch: value === "photo" ? thumbnail() : gradient(value) })),
  state.colours, setColours);
  $("settings").onsubmit = (event) => event.preventDefault();
  $("tall").oninput = (event) => setExaggeration(event.target.value);
  $("sun").oninput = (event) => setSun(event.target.value);
  $("sharp").onchange = (event) => { state.sharp = event.target.checked; setLayer(state.layer); };
  for (const button of document.querySelectorAll("#dock [data-mode]")) {
    button.onclick = () => setMode(button.dataset.mode);
  }
  $("measure").onclick = () => setMeasuring(!state.measuring);
  $("section-close").onclick = () => setMeasuring(false);
  $("section-save").onclick = saveLine;
  $("flood").onclick = () => setFlooding(!state.flooding);
  $("water-close").onclick = () => setFlooding(false);
  $("land").hidden = !known;
  $("land").onclick = () => setLanding(!state.landing);
  $("landing-close").onclick = () => setLanding(false);
  $("landing-back").onclick = () => { state.leftOut = []; showPlaces(); };
  $("landing-width").oninput = (event) => setWanted({ width: Number(event.target.value) });
  $("landing-slope").oninput = (event) => setWanted({ slope: Number(event.target.value) });
  $("water-level").oninput = (event) => setWaterLevel(event.target.value);
  $("water-move").onchange = (event) => {
    $("view").classList.toggle("placing", event.target.checked);
    hint(event.target.checked ? `${CLICK} where the water should come from.`
      : `${CLICK} anything to read its height.`, 5);
  };
  $("reset").onclick = reset;
  $("picture").onclick = () => {
    save(capture(1920, 1080), "3d-view.png");
    hint("Saved as 3d-view.png, 1920 × 1080 pixels.", 4);
  };
  $("theme").onclick = () => setTheme(state.theme === "dark" ? "light" : "dark");
  DARK.addEventListener("change", () => setTheme(DARK.matches ? "dark" : "light"));
  $("panel-toggle").onclick = () => setPanel(document.body.classList.contains("wide"));
  $("help-open").onclick = () => $("help").showModal();
  $("help-close").onclick = () => $("help").close();
  $("help").onclick = (event) => { if (event.target === $("help")) $("help").close(); };
  $("tour-play").onclick = playPause;
  $("tour-time").oninput = (event) => {
    camera.tour.playing = false;
    camera.seekTour((event.target.value / 1000) * camera.tour.seconds);
    changed = true;
  };
  camera.paceChanged = () => hint(`Speed ${camera.pace.toFixed(1)} ×`, 1.5);

  // A press that hardly moves is a click. A longer one turns the scene.
  let press = null;
  canvas.addEventListener("pointerdown", (event) => {
    press = press || event.button ? null : event; // a second finger cancels the first
    if (SMALL.matches) setPanel(false);
  });
  canvas.addEventListener("pointerup", (event) => {
    const from = press;
    press = null;
    if (!from || from.pointerId !== event.pointerId
      || Math.hypot(event.clientX - from.clientX, event.clientY - from.clientY) > 6) return;
    touchPixel(pickAt(event.clientX, event.clientY));
  });
  canvas.addEventListener("pointercancel", () => { press = null; });
  canvas.addEventListener("pointermove", (event) => {
    // Whoever has turned the scene once does not need the hint any more.
    if (press && state.mode === "orbit" && !state.measuring && $("hint").textContent
      && Math.hypot(event.clientX - press.clientX, event.clientY - press.clientY) > 30) hint("");
  });
  // Whoever comes with the Tab key sees where Enter reads the height. A mouse needs no cross.
  const showCross = (on) => { canvas.classList.toggle("tabbed", on); $("cross").hidden = !on; };
  canvas.addEventListener("focus", () => showCross(state.tabbed));
  canvas.addEventListener("blur", () => showCross(false));
  addEventListener("pointerdown", () => { state.tabbed = false; showCross(false); });

  for (const button of document.querySelectorAll(".pad button")) {
    const { key } = button.dataset;
    const hold = (down) => { camera.press(key, down); button.classList.toggle("held", down); };
    button.onpointerdown = (event) => { button.setPointerCapture(event.pointerId); hold(true); };
    button.onpointerup = button.onpointercancel = button.onlostpointercapture = () => hold(false);
    button.oncontextmenu = (event) => event.preventDefault();
    button.onkeydown = (event) => { if (event.key === "Enter") hold(true); };
    button.onkeyup = () => hold(false);
  }
  addEventListener("keydown", keyPressed);
  addEventListener("keyup", (event) => camera.press(keyName(event), false));
  addEventListener("blur", () => camera.keys.clear());
  new ResizeObserver(() => {
    if (state.stopped) return;
    resize();
    if (state.line.length === 2) showLine();
    draw();
  }).observe($("stage"));
}

const keyName = (event) => (event.code.startsWith("Shift") ? "Shift"
  : { NumpadAdd: "Equal", NumpadSubtract: "Minus" }[event.code] ?? event.code);

function keyPressed(event) {
  if (event.key === "Tab") state.tabbed = true;
  if (state.stopped || $("help").open || event.ctrlKey || event.metaKey || event.altKey) return;
  const focus = document.activeElement;
  const key = keyName(event);
  if (key.startsWith("Arrow") && focus?.matches("input")) return;
  if (["Space", "Enter"].includes(key) && focus?.matches("input, button, summary")) return;
  if (["KeyW", "KeyA", "KeyS", "KeyD"].includes(key) && state.mode !== "fly") {
    setMode("fly", { stay: true }); // flying starts where you are
  }
  if (key.startsWith("Arrow") || key === "Space") event.preventDefault();
  if (event.key === "?" || key === "KeyH") {
    $("help").showModal();
    return;
  }
  camera.press(key, true);
  if (event.repeat) return;
  const actions = {
    KeyO: () => setMode("orbit"),
    KeyF: () => setMode("fly"),
    KeyT: () => setMode("tour"),
    KeyM: () => setMeasuring(!state.measuring),
    KeyL: () => setFlooding(!state.flooding),
    KeyG: () => setLanding(!state.landing),
    KeyR: reset,
    KeyP: () => state.mode === "tour" && playPause(),
    KeyC: () => {
      const kinds = [...document.querySelectorAll("#modes input")].map((input) => input.value);
      setColours(kinds[(kinds.indexOf(state.colours) + 1) % kinds.length]);
    },
    Enter: () => touchPixel(view.pick(0, 0)),
    Escape: () => (state.measuring ? setMeasuring(false)
      : state.flooding && !state.reading ? setFlooding(false)
      : state.landing && !state.reading ? setLanding(false) : clearReading()),
  };
  map.layers.forEach((layer, i) => { actions[`Digit${i + 1}`] = () => setLayer(layer.name); });
  actions[key]?.();
}

function pickAt(clientX, clientY) {
  const area = $("view").getBoundingClientRect();
  return view.pick(((clientX - area.left) / area.width) * 2 - 1,
    1 - ((clientY - area.top) / area.height) * 2);
}

function reset() {
  if (state.mode !== "orbit") setMode("orbit");
  camera.glideTo(camera.overview);
  changed = true;
}

function playPause() {
  const { tour } = camera;
  if (!tour.playing && tour.time >= tour.seconds) tour.time = 0;
  tour.playing = !tour.playing;
  changed = true;
}

function capture(width = 1280, height = 720) {
  if (!view || state.stopped) return null;
  relight();
  return view.capture(width, height);
}

// ---- Start ----

function describe() {
  const [rows, columns] = about.shape;
  $("title").textContent = about.title;
  $("place").append(element("span", about.title));
  const count = `${columns} × ${rows} pixels`;
  if (known) {
    const [down, across] = about.pixel;
    const [tall, wide] = [down, across].map((v) => Number(v.toPrecision(3)));
    $("about-scale").textContent = `${distanceText(columns * across)} × `
      + `${distanceText(rows * down)}, ${count} of ${tall === wide ? "" : `${wide} × `}${tall} m. `
      + `${heightName()}, in metres.`;
  } else {
    $("about-scale").textContent = `${count}. Relative units, scale unknown: this photo does not `
      + "say how large its pixels are, so its heights have no unit.";
  }
  if (about.scores) {
    const metres = known ? ["RMSE", "MAE", "bias"] : [];
    $("scores").append(...pairs(Object.entries(about.scores).map(([name, value]) => [name,
      typeof value !== "number" ? value ?? "not known"
        : signed(value.toFixed(2)) + (metres.includes(name) ? " m" : "")])));
    $("accuracy").hidden = false;
  }
  $("notes").hidden = !about.notes.length;
  $("notes").querySelector("ul").append(...about.notes.map((text) => element("li", text)));
  $("credits").append(...[...about.credits, "3D engine: three.js, MIT licence.",
    "Typeface: B612, SIL Open Font License."].map((text) => element("li", text)));
  $("licences").textContent = $("licence-text").textContent.trim();
  $("help-numbers").textContent = "“Above the ground nearby” compares a pixel with the low places "
    + `${known ? "within 30 m of it" : "around it"}. The slope comes from the eight pixels around `
    + "a point. All numbers come from the heights in this file, not from the picture, so the "
    + "height scale and the upright walls never change them. The flood covers every pixel that is "
    + "lower than the water and connected to its source over pixels that are lower too."
    + (about.spread ? " “Probably wrong by about” is what the network itself expects its error to "
      + "be. It is made so that about six in ten heights are closer to the truth than that"
      + (about.absolute ? ". Errors of the elevation model or of measured points are not part of "
        + "it." : ".") + " On a measured line it takes the errors of both ends as independent." : "");
  $("water-flat").hidden = !known || about.absolute;
  $("water-limits").textContent = "An illustration, not a forecast. It ignores drains, flow, rain "
    + `and time, and the heights ${known ? "can be several metres off" : "have no unit"}.`;
  $("water-move-text").textContent = `${CLICK} moves the source`;
}

const CONTROLS = ["bottom", "pins", "panel-toggle", "settings"];

function showStill(text) {
  state.stopped = true;
  $("still").hidden = false;
  $("view").hidden = true;
  $("still-text").textContent = text;
  for (const id of [...CONTROLS, "legend", "section", "water", "landing"]) $(id).hidden = true;
  if (!map) return;
  // The numbers do not need a graphics card.
  $("photo").style.cursor = "crosshair";
  $("photo").onclick = (event) => {
    const area = $("photo").getBoundingClientRect();
    const place = (at, length, count) => Math.max(0, Math.min(count - 1,
      Math.floor((at / length) * count)));
    state.reading = { row: place(event.clientY - area.top, area.height, about.shape[0]),
      column: place(event.clientX - area.left, area.width, about.shape[1]) };
    showReading();
  };
}

function hideStill() {
  state.stopped = false;
  $("still").hidden = true;
  $("view").hidden = false;
  for (const id of CONTROLS) $(id).hidden = false;
  $("section").hidden = state.line.length < 2;
  $("water").hidden = !state.flooding;
  $("landing").hidden = !state.landing;
  showLegend();
  changed = true;
}

async function start() {
  setTheme(DARK.matches ? "dark" : "light");
  setPanel(!SMALL.matches);
  describe();
  await new Promise((done) => { setTimeout(done, 30); }); // lets the browser show the page first
  try {
    map = await readMap();
  } catch (error) {
    showStill(typeof DecompressionStream === "undefined"
      ? "This browser is too old for a photo of this size. Use a current version."
      : `The heights in this file cannot be read (${error.message}).`);
    return;
  }
  const canvas = $("view");
  const context = canvas.getContext("webgl2", { alpha: true, antialias: true, depth: true,
    powerPreference: "high-performance" });
  if (!context) {
    showStill("This browser cannot show 3D graphics: WebGL 2 is missing or switched off. This is "
      + `the photo the scene is made from. ${CLICK} it to read heights.`);
    return;
  }
  await $("photo").decode();
  view = new View(canvas, context, $("photo"), map,
    FINGER.matches && SMALL.matches ? 640 : 1024); // phones have less memory
  camera = new Navigator(view, () => CALM.matches,
    (row, column) => readAt(row, column).aboveGround);
  canvas.setAttribute("aria-label", `3D view of ${about.title}`);
  canvas.addEventListener("webglcontextlost", () => showStill("The graphics card stopped the 3D "
    + "view. It comes back by itself if the card recovers. If it does not, reload the page. "
    + `${CLICK} the photo to read heights.`));
  canvas.addEventListener("webglcontextrestored", hideStill);
  hideStill();
  wire();
  setExaggeration(1);
  setSun(315);
  setTheme(state.theme);
  setLayer("Estimate");
  relightNeeded = false;
  resize();
  open();
  hint(FINGER.matches ? "Drag to turn, pinch to zoom, tap anything to read its height."
    : "Drag to turn, scroll to zoom, click anything to read its height.", 14);
  draw();
  requestAnimationFrame((now) => { last = now; frame(now); });
}

// The opening: the flat photo, seen from above, tilts back and its heights rise.
function open() {
  camera.place(camera.overview);
  if (CALM.matches) return;
  view.growth = 0;
  camera.place(camera.above);
  camera.glideTo(camera.overview, 2.6, (t) => {
    const part = Math.max(0, Math.min(1, (t - 0.12) / 0.75));
    view.growth = part * part * (3 - 2 * part);
    view.fitHeights();
  });
  view.fitHeights();
}

// For tests, and for pages that show this one inside them.
window.depthwizard = {
  state,
  readAt,
  capture,
  pickAt,
  screenOf(row, column) { // where a pixel of the photo is in the window
    const at = view.onScreen(view.pointOf(row, column));
    const area = $("view").getBoundingClientRect();
    return { ...at, x: at.x + area.left, y: at.y + area.top };
  },
  set: { layer: setLayer, colours: setColours, exaggeration: setExaggeration, sun: setSun,
    mode: setMode, measuring: setMeasuring, theme: setTheme, flooding: setFlooding,
    waterLevel: setWaterLevel, waterSource: setWaterSource, landing: setLanding,
    wanted: setWanted },
  get parts() { return { map, view, camera, flood, landing, found }; },
  ready: start(),
};
