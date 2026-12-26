// The text of each step, filled with the numbers of the scene. No number is typed by hand.

const metres = (v, digits = 1) => `${v.toFixed(digits)} m`;
const whole = (v) => Math.round(v).toLocaleString("en");
const safe = (text) => String(text).replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);

export const SHORT = { result: "Result", photo: "Photo", look: "Network", heights: "Heights", kinds: "Kinds",
  terrain: "Terrain", joined: "Joined", draped: "In 3D", check: "Laser" };

const RAMP = "#f1ecdc, #d5de9f, #8fc673, #38a884, #2488b4, #4b63c0, #8f45ad, #cf3a80";

export function words(name, about) {
  const [w, h] = about.size_m;
  const title = safe(about.title);
  const blocks = about.layers.blocks;
  switch (name) {
    case "photo": return `<h2>It starts with one flat photo</h2>
      <p>${title}, ${whole(w)} by ${whole(h)} m. ${safe(about.text)}</p>
      <p>The file holds colours and not a single height. A person guesses heights from shadows, roofs and
      treetops. The network has to learn that.</p>`;
    case "look": return `<h2>The network reads it in pieces</h2>
      <p>${about.windows.length > 1 ? `It goes through the photo in <b>${about.windows.length} overlapping windows</b>.`
        : "This photo fits into one window."} For each patch of ${whole(about.patch_m)} by ${whole(about.patch_m)} m it
      writes down <b>${whole(about.patches[1])} numbers</b> about what is there and what is around it.</p>
      <p>Patches with the same colour look alike to the network. Nobody told it which colours to use.</p>
      <p class="small">Red, green and blue are the three strongest directions of the ${whole(about.patches[1])}
      numbers. They hold ${whole(about.colours_keep * 100)}% of their variation.</p>`;
    case "heights": return `<h2>Heights rise out of the colours</h2>
      <p>From these numbers it tells for every pixel how far the thing there stands <b>above the ground</b>.</p>
      <div class="ramp"><span>0 m</span><i style="background:linear-gradient(90deg in srgb-linear, ${RAMP})"></i>
      <span>${whole(Math.max(8, about.above_max))} m</span></div>
      <p class="small">Drawn to scale. Nothing is exaggerated.</p>`;
    case "kinds": return `<h2>It also knows what stands there</h2>
      <ul class="keys"><li><i style="background:#dd3b2c"></i>Building</li><li><i style="background:#408e59"></i>Tree</li>
      <li><i style="background:#e6e1d2"></i>Ground</li></ul>
      <p>The same network tells ground, buildings and trees apart.${about.pins.length ? ` The program then outlines
      single buildings, <b>${whole(about.buildings)}</b> here, and gives each one a height.` : ""}</p>`;
    case "terrain": return `<h2>The ground comes from space</h2>
      <p>One photo cannot tell how high the ground itself lies. For that we take the free Copernicus elevation model,
      made from radar satellites.</p>
      <p>It is reliable over long distances, but it knows only one height for every 30 by 30 m:
      <b>${blocks.shape[1]} by ${blocks.shape[2]} blocks</b> for this whole photo.</p>`;
    case "joined": return `<h2>Both become one surface</h2>
      <p>What is wider than 30 m follows the elevation model. What is finer comes from the photo.</p>
      <p>Every pixel now has a height <b>above sea level</b>. Here they run from
      ${whole(about.surface[0])} to ${whole(about.surface[1])} m.</p>`;
    case "draped": return `<h2>Now you can fly through it</h2>
      <p>The photo goes back on top. In the full view you steer yourself, click for heights, measure lines, let the
      water rise and look for level places to land.</p>
      <p><a class="button" href="scenes/${encodeURIComponent(about.name)}/view.html">Open ${title} in the full view</a></p>`;
    case "check": {
      const { scores, alone } = about;
      return `<h2>And how true is it?</h2>
      <p>A plane with a laser has measured this place. Pull the border to compare.</p>
      <label class="slide"><span>Ours</span><input id="wipe" type="range" min="0" max="100" value="50"
        aria-label="Border between our surface and the laser"><span>Laser</span></label>
      <div class="choice" role="group" aria-label="Colours"><button type="button" data-paint="0" aria-pressed="true">Photo</button>
      <button type="button" data-paint="4" aria-pressed="false">Differences</button></div>
      <div class="versus"><b>${metres(scores.RMSE)}</b><span>${alone ? "our error" : "our error, heights above ground"}</span><span></span>
      ${alone ? `<b>${metres(alone.RMSE)}</b><span>elevation model alone</span><span></span>` : ""}</div>
      <p class="small">Error means RMSE, which counts large misses more. In the differences, red is too high, blue too
      low, and full colour is 10&nbsp;m.</p>`;
    }
    default: return "";
  }
}
