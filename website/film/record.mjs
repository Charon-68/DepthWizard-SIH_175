// Records the film picture by picture from the website itself, so nothing in it is drawn by hand.
//
//     node website/film/record.mjs FOLDER ADDRESS [shot ...]
//
// FOLDER holds timed.json from voice.py and gets one video for each shot. Needs Chrome and ffmpeg.
// PUPPETEER points to an installed puppeteer-core.

import { spawn } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";

const puppeteer = createRequire(import.meta.url)(process.env.PUPPETEER);
const [folder, address, ...wanted] = process.argv.slice(2);
const FPS = 30;
const PROOF = Number(process.env.PROOF ?? 1); // 30: only one picture for each second, to look at
const smooth = (x) => x * x * (3 - 2 * x);
const part = (x, from, to) => smooth(Math.min(1, Math.max(0, (x - from) / (to - from))));
const between = (pair, x, otherwise = 0) => (pair ? pair[0] + (pair[1] - pair[0]) * x : otherwise);

const STYLE = `
#film-words { position: fixed; z-index: 20; left: 50%; bottom: 46px; transform: translateX(-50%); width: max-content;
  box-sizing: border-box; max-width: 1380px; text-align: center; text-wrap: balance; font: 400 33px/1.4 "B612"; color: #15252d;
  background: rgb(247 249 249 / .94); padding: 14px 28px 15px; border-radius: 4px; }
#film-title { position: fixed; z-index: 20; left: 92px; top: 76px; color: #15252d; }
#film-title b { display: block; font: 680 118px/1 "Archivo"; font-stretch: 122%; letter-spacing: -.025em; }
#film-title span { display: block; margin-top: 20px; font: 400 32px/1.4 "B612"; }
#film-credit { position: fixed; z-index: 20; right: 40px; top: 32px; font: 400 17px/1.4 "B612"; color: #435761; max-width: 640px; text-align: right; }
#film-fade { position: fixed; inset: 0; z-index: 30; background: #e6edef; pointer-events: none; }
body.bars { overflow: hidden; background: #f4f7f7; } body.bars #stage, body.bars #steps, body.bars header, body.bars #bar, body.bars #scale { display: none !important; }
html:has(body.bars), body.bars, body.bars main, body.bars #rest { display: block; margin: 0; width: 100%; max-width: none; padding: 0; background: #f4f7f7; }
body.bars #rest section { max-width: none; padding: 92px 150px; font-size: 26px; } body.bars #get, body.bars .aside { display: none !important; }
body.bars h2 { font-size: 78px; } body.bars .columns { display: block; margin-top: 24px; } body.bars #rest p { max-width: 58em; }
body.bars .bars { grid-template-columns: 190px 1fr; gap: 19px 24px; } body.bars .bars .bar { height: 31px; font-size: 24px; }
body.bars .legend, body.bars .note { font-size: 23px; }`;

async function overlay(page) {
  await page.addStyleTag({ content: STYLE });
  await page.evaluate(() => {
    for (const id of ["film-words", "film-title", "film-credit", "film-fade"]) {
      const node = document.createElement("div");
      node.id = id;
      document.body.append(node);
    }
    window.filmFrame = ({ words, title, titleSeen, credit, fade }) => {
      const set = (id, html, seen = 1) => {
        const node = document.getElementById(id);
        if (node.innerHTML !== html) node.innerHTML = html;
        if (id === "film-words" && node.dataset.for !== html) {
          node.dataset.for = html; // as wide as its longest line, not as the longest it may be
          node.style.width = "max-content";
          const range = document.createRange();
          range.selectNodeContents(node);
          node.style.width = `${Math.ceil(Math.max(0, ...[...range.getClientRects()].map((b) => b.width))) + 60}px`;
        }
        node.style.opacity = seen;
        node.style.visibility = html || id === "film-fade" ? "visible" : "hidden";
      };
      set("film-words", words);
      set("film-title", title ? `<b>${title[0]}</b><span>${title[1]}</span>` : "", titleSeen);
      set("film-credit", credit);
      set("film-fade", "", fade);
    };
  });
}

// A clock that only moves when told, for pages that animate by themselves.
const SLOW_CLOCK = () => {
  let now = 0;
  let waiting = new Map();
  let number = 0;
  performance.now = () => now;
  window.requestAnimationFrame = (f) => { waiting.set(++number, f); return number; };
  window.cancelAnimationFrame = (id) => waiting.delete(id);
  window.tick = (ms) => {
    now += ms;
    const due = [...waiting.values()];
    waiting = new Map();
    for (const f of due) f(now);
  };
};

const makers = {
  async model(page, shot) {
    await page.goto(`${address}/#place=${shot.place}`);
    await page.waitForFunction("window.depthwizard && document.body.classList.contains('ready')", { timeout: 60000 });
    await overlay(page);
    const steps = await page.evaluate(async (place) => {
      await depthwizard.film(place);
      return { names: depthwizard.names(), credit: depthwizard.about().credit.split(" Elevation model:")[0] };
    }, shot.place);
    const [a, b] = [shot.from, shot.to].map((name) => steps.names.indexOf(name));
    if (a < 0 || b < 0) throw new Error(`${shot.place} has no step ${a < 0 ? shot.from : shot.to}`);
    return async (x, seconds, words) => {
      let place = a + (b - a) * (shot.from === shot.to ? 0 : Math.min(1, Math.max(0,
        (x - (shot.when?.[0] ?? 0.05)) / ((shot.when?.[1] ?? 0.65) - (shot.when?.[0] ?? 0.05)))));
      if (shot.skip) place = place - a < 1e-6 ? a : Math.max(place, b - 1 + (place - a) / (b - a)); // straight to the last change
      await page.evaluate((place, options, frame) => { depthwizard.at(place, options); filmFrame(frame); }, place, {
        seconds: 0, border: between(shot.border, part(x, 0.12, 0.95), 0.5), turn: between(shot.camera?.turn, x),
        tilt: between(shot.camera?.tilt, x),
        free: shot.title ? [0.10, 0.27, 0.90, 0.88] : [0.07, 0.09, 0.93, 0.83],
      }, { words, title: shot.title, titleSeen: part(x, 0.12, 0.35), credit: shot.credit ?? steps.credit, fade: shot.fade(x) });
    };
  },
  async bars(page, shot) {
    await page.goto(address);
    await page.waitForFunction("window.depthwizard", { timeout: 60000 });
    await overlay(page);
    await page.evaluate(async () => {
      await depthwizard.film(depthwizard.list[0].name);
      document.body.classList.remove("film");
      document.body.classList.add("bars");
      for (const bar of document.querySelectorAll(".bars i")) bar.dataset.full = parseFloat(bar.style.width);
      scrollTo(0, 0);
    });
    return (x, seconds, words) => page.evaluate((grow, frame) => {
      document.querySelectorAll(".bars i").forEach((bar) => { bar.style.width = `${bar.dataset.full * grow}%`; });
      filmFrame(frame);
    }, part(seconds, 0.3, 1.8), { words, credit: "Validation places. The final test is still to come.", fade: shot.fade(x) });
  },
  // Water rises in the first place. Then the second one shows level places to land.
  async viewer(page, shot) {
    const open = async (view, place) => {
      await view.setViewport({ width: 1920, height: 1080, deviceScaleFactor: 1 });
      await view.evaluateOnNewDocument(SLOW_CLOCK);
      await view.goto(`${address}/scenes/${place}/view.html`);
      await new Promise((r) => setTimeout(r, 2500));
      for (let i = 0; i < 150; i++) await view.evaluate("tick(33)");
      await overlay(view);
      await view.addStyleTag({ content: "#film-words { bottom: 118px } #hint, .hint { visibility: hidden }" }); // above the buttons
      await view.mouse.move(820, 420);
      await view.mouse.down();
    };
    const second = await page.browser().newPage();
    await open(second, shot.then);
    await second.evaluate((width) => {
      document.getElementById("land").click();
      const slider = document.getElementById("landing-width");
      slider.value = width;
      slider.dispatchEvent(new Event("input", { bubbles: true }));
    }, shot.width);
    await page.bringToFront();
    await open(page, shot.place);
    let wet = false;
    return async (x, seconds, words) => {
      const late = x >= shot.change;
      const view = late ? second : page;
      if (late && shot.shown !== second) await second.bringToFront();
      shot.shown = view;
      await view.mouse.move(820 + 260 * (late ? x - shot.change : x), 420); // turns slowly, as a hand would
      if (!late && x > 0.3) {
        if (!wet) await page.evaluate(() => document.getElementById("flood").click());
        wet = true;
        await page.evaluate((share) => {
          const level = document.getElementById("water-level");
          level.value = Number(level.min) + (Number(level.max) - Number(level.min)) * share;
          level.dispatchEvent(new Event("input", { bubbles: true }));
        }, 0.08 + 0.32 * part(x, 0.34, shot.change - 0.06));
      }
      await view.evaluate((frame) => { tick(1000 / 30); filmFrame(frame); }, { words, credit: "", fade: shot.fade(x) });
    };
  },
  async app(page, shot) {
    // Pictures of the running program, taken beforehand: app-1.png, app-2.png ...
    const files = [1, 2, 3, 4, 5].map((n) => `${folder}/app-${n}.png`).filter(existsSync);
    const pictures = files.map((f) => `data:image/png;base64,${readFileSync(f).toString("base64")}`);
    await page.goto(address);
    await overlay(page);
    await page.evaluate((list) => {
      document.body.classList.add("film");
      document.body.insertAdjacentHTML("beforeend", `<div id="app-shots" style="position:fixed;inset:0;z-index:15;background:linear-gradient(#cfdde3,#f4f7f7)">${
        list.map((src) => `<img src="${src}" style="position:absolute;left:50%;top:42%;height:820px;transform:translate(-50%,-50%);border-radius:6px;box-shadow:0 18px 60px rgb(21 37 45/.28)">`).join("")}</div>`);
    }, pictures);
    await new Promise((r) => setTimeout(r, 800));
    return (x, seconds, words) => page.evaluate((x2, frame) => {
      const images = [...document.querySelectorAll("#app-shots img")];
      images.forEach((image, i) => {
        const at = x2 * images.length - i;
        image.style.opacity = i === 0 ? 1 : Math.min(1, Math.max(0, at / 0.18));
        image.style.transform = `translate(-50%,-50%) scale(${0.97 + 0.02 * x2})`;
      });
      filmFrame(frame);
    }, x, { words, credit: "", fade: shot.fade(x) });
  },
};

const shots = JSON.parse(readFileSync(`${folder}/timed.json`, "utf8"));
const browser = await puppeteer.launch({ headless: true, args: ["--no-first-run", "--use-angle=metal", "--hide-scrollbars"],
  executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" });
for (const [i, shot] of shots.entries()) {
  if (wanted.length && !wanted.includes(shot.id)) continue;
  const count = Math.round(shot.seconds * FPS);
  // Shots of another place or kind fade in and out. The same place goes on without a break.
  const same = (other) => other && !shot.kind && !other.kind && other.place === shot.place;
  const [cutBefore, cutAfter] = [i > 0 && !same(shots[i - 1]), !same(shots[i + 1])];
  shot.fade = (x) => Math.max(cutBefore ? 1 - part(x * shot.seconds, 0, 0.4) : 0,
    cutAfter ? part(x * shot.seconds, shot.seconds - 0.35, shot.seconds - 0.02) : 0);
  const page = await browser.newPage();
  page.on("pageerror", (error) => console.error(shot.id, String(error)));
  await page.setViewport({ width: 1920, height: 1080, deviceScaleFactor: 1 });
  const draw = await makers[shot.kind ?? "model"](page, shot);
  const coder = spawn("ffmpeg", ["-y", "-loglevel", "error", "-f", "image2pipe", "-c:v", "mjpeg", "-r", String(FPS), "-i", "-",
    "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-r", String(FPS), `${folder}/${String(i).padStart(2, "0")}-${shot.id}.mp4`],
  { stdio: ["pipe", "inherit", "inherit"] });
  for (let k = 0; k < count; k++) {
    const seconds = k / FPS;
    const line = shot.lines.find((l) => seconds >= l.from - 0.15 && seconds < l.to + 0.3);
    await draw(k / (count - 1), seconds, shot.title ? "" : line?.text ?? "");
    if (k % PROOF) continue;
    const picture = await (shot.shown ?? page).screenshot({ type: "jpeg", quality: 95, optimizeForSpeed: true });
    if (!coder.stdin.write(picture)) await new Promise((r) => coder.stdin.once("drain", r));
  }
  coder.stdin.end();
  await new Promise((r) => coder.on("close", r));
  await page.close();
  console.log(shot.id, count, "pictures");
}
await Promise.race([browser.close(), new Promise((r) => setTimeout(r, 5000))]); // Chrome sometimes never answers
browser.process()?.kill();
process.exit(0);
