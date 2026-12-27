import { patient } from "./data.js";
import { Pace, approach } from "./pace.js";
import { part, stepsFor, viewAt } from "./phases.js";
import { Places } from "./places.js";
import { SHORT, words } from "./words.js";
import { Stage } from "./scene.js";

const $ = (id) => document.getElementById(id);
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const narrow = matchMedia("(max-width: 60rem)");
const asked = new URLSearchParams(location.hash.slice(1));

let stage;
let places;
let pace;
let sharp = true;      // all points of the screen, or fewer while something moves
let goal = 0;          // where scrolling wants to be. `at` glides there
let calmFor = 0;
let rested = 0;        // seconds without movement
let names = [];
let about;
let at = 0;            // place in the steps, from scrolling
let risen = 1;         // the slider at the start
let turned = [0, 0];   // dragging, degrees
let wipe = 0.5;
let paint = null;
let opening = null;    // when the first rise began
let playing = null;
let film = null;       // set from outside while recording
let dirty = true;
let spin = 0;

function problem(text) {
  $("problem").textContent = text;
  $("problem").hidden = false;
}

// ---- The page around the model ----

function hero(list) {
  return `<h1>DepthWizard</h1>
    <p class="lead">Turns one photo from above into a map of heights that you can fly through.</p>
    <label class="slide"><span>Flat</span><input id="rise" type="range" min="0" max="100" value="100"
      aria-label="Pull the photo up into 3D"><span>Heights</span></label>
    <div id="scenes" role="group" aria-label="Places">${list.map((s) => `<button type="button" data-scene="${s.name}">
      <img src="scenes/${s.name}/small.webp" alt="" width="480" height="360" loading="lazy">${s.short ?? s.title}</button>`).join("")}</div>`;
}

function writeSteps(list) {
  const steps = $("steps");
  while (steps.children.length > names.length) steps.lastElementChild.remove();
  names.forEach((name, i) => {
    let section = steps.children[i];
    if (!section) {
      section = document.createElement("section");
      section.className = "step";
      section.innerHTML = `<div><div class="text"></div></div>`;
      steps.append(section);
    }
    section.dataset.name = name;
    if (i) section.querySelector(".text").innerHTML = words(name, about);
    else if (!section.querySelector("h1")) section.querySelector(".text").innerHTML = hero(list);
  });
  $("scale").innerHTML = `<ol>${names.map((name, i) => `<li><button type="button" data-step="${i}"
    aria-label="${SHORT[name]}">${SHORT[name]}</button></li>`).join("")}<span id="needle"></span></ol>`;
  $("credit").textContent = about.credit.split(" Elevation model:")[0];
  for (const button of $("scenes").children) button.setAttribute("aria-pressed", button.dataset.scene === about.name);
  $("pins").innerHTML = about.pins.map((pin) => `<div class="pin"><b>${pin.height.toFixed(0)} m</b><i></i></div>`).join("");
}

function whereScrolled() {
  const height = innerHeight;
  let place = 0;
  [...$("steps").children].forEach((section, i) => {
    if (i) place += Math.min(1, Math.max(0, (height - section.getBoundingClientRect().top) / (height * 0.98)));
  });
  const past = $("rest").getBoundingClientRect().top;
  document.body.classList.toggle("moved", scrollY > height * 0.35);
  document.body.classList.toggle("past", past < height * 0.8);
  return place;
}

const placeOf = (i) => {
  const section = $("steps").children[i];
  return i ? section.getBoundingClientRect().top + scrollY + 2 : 0;
};
let glide = null;
function goTo(i, seconds = 1.6) {
  const to = placeOf(Math.min(names.length - 1, Math.max(0, i)));
  if (calm.matches) { scrollTo(0, to); return; }
  glide = { from: scrollY, to, start: performance.now(), seconds, step: i };
}
function follow(now) {
  if (!glide) return;
  const x = Math.min(1, (now - glide.start) / (glide.seconds * 1000));
  scrollTo(0, glide.from + (glide.to - glide.from) * part(x, 0, 1));
  if (x === 1) glide = null;
}

// ---- Playing all steps, for a talk ----

const STAY = { result: 1.5, photo: 4.5, look: 6, heights: 5.5, kinds: 5.5, terrain: 6.5, joined: 5.5, draped: 6, check: 9 };
function play(on) {
  playing = on ? { step: Math.round(at) >= names.length - 1 ? -1 : Math.round(at), next: 0 } : null;
  $("play-text").textContent = on ? "Pause" : "Play all steps";
  $("play-icon").setAttribute("d", on ? "M6 5h4v14H6zM14 5h4v14h-4z" : "M7 4.5v15l12-7.5z");
  if (!on) glide = null;
}
function playOn(now) {
  if (!playing || now < playing.next) return;
  playing.step += 1;
  if (playing.step >= names.length) { play(false); return; }
  const travel = playing.step ? (names[playing.step] === "look" ? 4.5 : 3.2) : 0.6;
  goTo(playing.step, travel);
  playing.next = now + (travel + STAY[names[playing.step]]) * 1000;
}

// ---- Drawing ----

function resize() {
  const wide = film ? film.wide : document.documentElement.clientWidth;
  const high = film ? film.high : innerHeight;
  pace.most = Math.min(devicePixelRatio, narrow.matches ? 1.75 : 2);
  stage.resize(wide, high, film ? 1 : sharp ? pace.most : Math.min(pace.most, pace.ratio));
  dirty = true;
}

function drawPins(view) {
  const pins = $("pins");
  const show = view.pins > 0.01 && about.pins.length;
  pins.style.opacity = show ? view.pins : 0;
  if (!show) return;
  about.pins.forEach((pin, i) => {
    const [x, y] = stage.onScreen(pin.at, view);
    const node = pins.children[i];
    const tall = (narrow.matches && !film ? 22 : 46) + (i % 3) * 14;
    node.style.transform = `translate(${x.toFixed(1)}px, ${(y - tall).toFixed(1)}px)`;
    node.querySelector("i").style.height = `${tall}px`;
  });
}

function drawSides(view) {
  const show = view.laser > 0.9 && about.layers.laser;
  $("sides").hidden = !show;
  if (!show) return;
  for (const [id, x] of [["side-ours", wipe * 0.5], ["side-laser", wipe + (1 - wipe) * 0.5]]) {
    const [px, py] = stage.onScreen([x, 0.985], view);
    $(id).style.left = `${px}px`;
    $(id).style.top = `${py + 26}px`;
    $(id).hidden = id === "side-ours" ? wipe < 0.12 : wipe > 0.88;
  }
}

// The part of the screen that texts and buttons leave to the model: left, top, right, bottom.
function free(start) {
  if (narrow.matches) return [0.03, 0.15, 0.97, 0.47 - 0.03 * start];
  return [0.37 + 0.06 * start, 0.1, 0.88, 0.88];
}

function draw(place, seconds) {
  const view = viewAt(names, place);
  if (place < 0.001 && risen < 1) {
    Object.assign(view, { wave: risen, scan: 0, lift: [0, 1], ground: [0, 1], solid: part(risen, 0, 1),
      shade: part(risen, 0, 0.7), paint: [0, 0] });
  }
  const start = 1 - part(place, 0, 0.6);
  const flying = names.indexOf("draped");
  const near = Math.max(0, 1 - Math.abs(place - flying));
  const drift = calm.matches && !film ? 0 : Math.sin(seconds * 0.16) * 24 * start + Math.sin(seconds * 0.12) * 12 * near;
  const last = names.at(-1) === "check" && place > names.length - 1.5;
  stage.draw(view, { turn: turned[0] + drift, tilt: turned[1], wipe, paint: last ? paint : null,
    free: film?.free ?? free(start) });
  drawPins(view);
  drawSides(view);
  return view;
}

let shown = -1;
function mark() {
  const i = Math.round(at);
  const needle = $("needle");
  const one = 1 / names.length;
  if (narrow.matches) { needle.style.top = ""; needle.style.left = `${(at + 0.5) * one * 100}%`; }
  else { needle.style.left = ""; needle.style.top = `${(at + 0.5) * one * 100}%`; }
  if (i === shown) return;
  shown = i;
  $("scale").querySelectorAll("button").forEach((b, k) => {
    if (k === i) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current");
  });
}

let before = 0;
function frame(now) {
  requestAnimationFrame(frame);
  if (film || !about) return;
  const waited = now - before;
  const passed = Math.min(0.1, waited / 1000);
  before = now;
  follow(now);
  playOn(now);
  goal = whereScrolled();
  if (document.body.classList.contains("past") && $("rest").getBoundingClientRect().top <= 0) return;
  if (opening !== null) {
    risen = Math.min(1, (now - opening) / 2600);
    if ($("rise")) $("rise").value = risen * 100;
    if (risen === 1) opening = null;
    dirty = true;
  }
  const place = calm.matches ? goal : approach(at, goal, passed);
  const drifting = !calm.matches && (place < 0.6 || Math.abs(place - names.indexOf("draped")) < 1);
  if (drifting) spin += passed;
  const moves = place !== at || drifting || dirty;
  if (moves) {
    const coarser = !sharp && rested === 0 && pace.seen(waited);
    rested = 0;
    if (sharp || coarser) { sharp = false; resize(); }
  } else {
    rested += passed;
    if (!sharp && rested > 0.15) { sharp = true; resize(); }
  }
  if (moves || dirty) {
    at = place;
    dirty = false;
    draw(at, spin);
    mark();
  }
  // Rarely enough that the slow turning at the start does not show it.
  if (!glide && opening === null && risen === 1 && place === goal && !dragged && ++calmFor % 8 === 0) places.handOver();
}

// ---- Choosing a place ----

const nextPicture = () => new Promise((done) => { requestAnimationFrame(done); });

function told(name, share) {
  const button = document.querySelector(`[data-scene="${name}"]`);
  button?.style.setProperty("--share", share);
  if (name === wanted) $("wait-share").style.transform = `scaleX(${share})`;
}

let loading = 0;
let wanted = null;
async function show(name, list) {
  const turnNumber = ++loading;
  wanted = name;
  const waits = (on) => { for (const b of $("scenes")?.children ?? []) b.toggleAttribute("data-waits", on && b.dataset.scene === name); };
  waits(true);
  let model;
  try {
    // The place before stays on the screen and keeps moving until the new one is complete.
    model = await places.get(name);
    while (!film && turnNumber === loading && stage.handOver(model)) await nextPicture();
  } catch (error) {
    waits(false);
    $("wait").hidden = true;
    if (turnNumber !== loading) return;
    problem(`This place could not be loaded. ${location.protocol === "file:" ? "Open the page through a small web server: "
      + "double-click “Open website”." : error.message}`);
    return;
  }
  if (turnNumber !== loading) return;
  $("problem").hidden = true;
  $("wait").hidden = true;
  about = Object.assign(model.about, { name });
  names = stepsFor(about);
  stage.use(model);
  places.tidy(name);
  [paint, wipe, turned, shown, spin] = [null, 0.5, [0, 0], -1, 0];
  writeSteps(list);
  resize();
  if (!film) {
    const opens = !calm.matches && at <= 0.5;
    risen = opens ? 0 : 1;
    // The rise begins when the first picture stands, not while it is still being made.
    if (opens) {
      const began = turnNumber;
      nextPicture().then(nextPicture).then(nextPicture).then(() => {
        if (began === loading && risen === 0) opening = performance.now() + 120;
      });
    }
    history.replaceState(null, "", `#place=${name}`);
  }
  dirty = true;
  waits(false);
  document.body.classList.add("ready");
}

function chart(scores) {
  const rows = [["urban", "Town"], ["sparse", "Open land"], ["hilly", "Hills"], ["forest", "Forest"], ["all", "Together"]];
  const { ours, alone } = scores["against laser"];
  const most = Math.max(...rows.flatMap(([key]) => [ours[key].RMSE, alone[key].RMSE]));
  const bar = (value, kind) => `<div class="bar ${kind}"><i style="width:${(78 * value) / most}%"></i>${value.toFixed(1)} m</div>`;
  $("chart-laser").innerHTML = `<div class="legend"><span><i></i>DepthWizard</span><span class="alone"><i></i>Elevation model
    alone</span></div><div class="bars">${rows.map(([key, label]) => `<span>${label}</span><div class="pair">
    ${bar(ours[key].RMSE, "ours")}${bar(alone[key].RMSE, "alone")}</div>`).join("")}</div>
    <figcaption class="note" style="margin-top:1.2rem">RMSE against laser, one pixel is 50 cm. Network ${scores.network}.</figcaption>`;
  const srtm = scores["against SRTM"];
  document.querySelector("[data-score=srtm-ours]").textContent = `${srtm.ours.all.RMSE.toFixed(1)} m`;
  document.querySelector("[data-score=srtm-alone]").textContent = `${srtm.alone.all.RMSE.toFixed(1)} m`;
}

let dragged = false;
function listen(list) {
  // A small picture that got lost on a slow line is asked for again.
  document.addEventListener("error", ({ target }) => {
    const tries = Number(target.dataset?.tries ?? 0) + 1;
    if (target.tagName !== "IMG" || tries > 4) return;
    target.dataset.tries = tries;
    setTimeout(() => { target.src = `${target.src.split("?")[0]}?${tries}`; }, 1000 * tries);
  }, true);
  // Pointing at a place is enough to have it ready for the click.
  document.addEventListener("pointerover", (event) => {
    const name = event.target.closest?.("[data-scene]")?.dataset.scene;
    if (name && name !== about?.name) places.get(name).catch(() => {});
  });
  addEventListener("resize", resize);
  for (const kind of ["wheel", "touchstart"]) {
    addEventListener(kind, () => { glide = null; if (playing) play(false); }, { passive: true });
  }
  document.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    if (button.dataset.scene) show(button.dataset.scene, list);
    else if (button.dataset.step) { play(false); goTo(Number(button.dataset.step)); }
    else if (button.dataset.paint) {
      paint = Number(button.dataset.paint) || null;
      for (const b of button.parentElement.children) b.setAttribute("aria-pressed", b === button);
      dirty = true;
    } else if (button.id === "play") play(!playing);
  });
  document.addEventListener("input", (event) => {
    if (event.target.id === "rise") { opening = null; risen = event.target.value / 100; dirty = true; }
    if (event.target.id === "wipe") { wipe = event.target.value / 100; dirty = true; }
  });
  addEventListener("keydown", (event) => {
    if (event.target.matches("input, a") || event.metaKey || event.ctrlKey || event.altKey) return;
    const way = { ArrowRight: 1, PageDown: 1, ArrowLeft: -1, PageUp: -1 }[event.key];
    if (!way || document.body.classList.contains("past")) return;
    const to = (glide?.step ?? Math.round(goal)) + way;
    if (to < 0 || to >= names.length) return;
    event.preventDefault();
    if (playing) play(false);
    goTo(to);
  });
  // Dragging turns the model. On a phone, up and down still scrolls the page.
  let from = null;
  addEventListener("pointerdown", (event) => {
    if (event.target.closest("button, input, a, #rest, .ramp, h1, h2, p")) return;
    from = [event.clientX, event.clientY, ...turned];
    dragged = true;
    if (event.pointerType === "mouse") event.preventDefault();
  });
  addEventListener("pointermove", (event) => {
    if (!from) return;
    turned = [from[2] - (event.clientX - from[0]) * 0.3,
      event.pointerType === "mouse" ? Math.min(50, Math.max(-50, from[3] + (event.clientY - from[1]) * 0.2)) : from[3]];
    dirty = true;
  });
  for (const kind of ["pointerup", "pointercancel"]) addEventListener(kind, () => { from = null; dragged = false; });
  $("view").addEventListener("webglcontextlost", (event) => {
    event.preventDefault();
    problem("The graphics chip stopped the 3D picture. Load the page again.");
  });
}

async function begin() {
  const read = (file) => patient(async () => {
    const answer = await fetch(file);
    if (!answer.ok) throw new Error(`${file} (${answer.status})`);
    return answer.json();
  });
  // The numbers and names further down do not hold up the model.
  read("scores.json").then(chart).catch((error) => problem(`The scores could not be loaded: ${error.message}`));
  const list = await read("scenes/list.json");
  const first = list.some((s) => s.name === asked.get("place")) ? asked.get("place") : list[0].name;
  $("wait-photo").src = `scenes/${first}/small.webp`;
  try {
    stage = new Stage($("view"));
  } catch {
    problem("This browser cannot draw in 3D. Accuracy and downloads are further down on this page.");
    return;
  }
  const small = narrow.matches || (navigator.deviceMemory ?? 8) < 4;
  pace = new Pace(Math.min(devicePixelRatio, 2));
  places = new Places(stage, { small, room: (small ? 160 : 600) * 1e6, told });
  listen(list);
  const shows = show(first, list);
  // Title, places and texts stand long before the model is there.
  about = { ...await read(`scenes/${first}/scene.json`), name: first };
  if (!document.body.classList.contains("ready")) {
    names = stepsFor(about);
    writeSteps(list);
  }
  Promise.all(list.map(({ name }) => read(`scenes/${name}/scene.json`))).then((all) => {
    $("credits").innerHTML = all.map((s) => `<li><b>${s.title}</b> ${s.credit}</li>`).join("");
  }).catch(() => { $("credits").textContent = "The names could not be loaded. Load the page again."; });
  await shows;
  if (asked.has("step")) { scrollTo(0, placeOf(Number(asked.get("step")))); at = whereScrolled(); }
  requestAnimationFrame(frame);
  // For recording and tests: draws one exact moment, independent of the clock and of scrolling.
  window.depthwizard = {
    list, names: () => names, about: () => about, stage, places, pace,
    async film(name, { wide = 1920, high = 1080, free = [0.06, 0.08, 0.94, 0.86] } = {}) {
      film = { wide, high, free };
      document.body.classList.add("film");
      await show(name, list);
    },
    at(place, { seconds = 0, rise = 1, border = 0.5, colours = null, turn = 0, tilt = 0, free } = {}) {
      [risen, wipe, paint, turned] = [rise, border, colours, [turn, tilt]];
      if (free) film.free = free;
      return draw(place, seconds).name;
    },
  };
}

begin().then(async () => {
  // The opening has the computer for itself.
  while (opening !== null || risen < 1) await nextPicture();
  const from = places?.known.size ? window.depthwizard.list.map((s) => s.name) : [];
  if (!navigator.connection?.saveData) places?.rest(from, () => about?.name);
}).catch((error) => { problem(`The page could not start: ${error.message}`); throw error; });
