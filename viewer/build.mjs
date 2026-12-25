// Puts the page, its style, its script, the typeface and the licences into one template.
// Python fills in the title, the photo and the heights (src/viewer.py).
//
//     npm ci && npm run build

import { createHash } from "node:crypto";
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { build } from "esbuild";

const here = (path) => new URL(path, import.meta.url);
const read = (path) => readFileSync(here(path), "utf8");

const { outputFiles } = await build({
  entryPoints: [here("src/main.js").pathname],
  bundle: true, minify: true, format: "iife", target: "es2022", write: false,
  legalComments: "none", // the full licence texts are added below
});

const font = (weight) => {
  const file = readFileSync(here(
    `node_modules/@fontsource/b612/files/b612-latin-${weight}-normal.woff2`));
  return `@font-face{font-family:"B612";font-weight:${weight};font-display:block;src:url(data:font/`
    + `woff2;base64,${file.toString("base64")}) format("woff2")}`;
};
const licences = [
  ["three.js", "node_modules/three/LICENSE"],
  ["B612", "node_modules/@fontsource/b612/LICENSE"],
].map(([name, path]) => `${name}\n\n${read(path).trim()}`).join("\n\n\n");

const parts = {
  style: font(400) + font(700) + read("src/style.css").replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/\s*\n\s*/g, " "),
  licences: licences.replaceAll("<", "(").replaceAll(">", ")"), // addresses in angle brackets
  script: outputFiles[0].text.trim(),
};
if (/<\/(script|style)/i.test(parts.script + parts.style)) throw new Error("the page would break");

// A mark of the sources, so that a test can tell when the committed page is out of date.
const sources = ["build.mjs", "package-lock.json",
  ...readdirSync(here("src")).filter((name) => !name.startsWith(".")).sort()
    .map((name) => `src/${name}`)];
const mark = createHash("sha256");
for (const name of sources) mark.update(readFileSync(here(name)));

let page = read("src/page.html");
for (const [name, text] of Object.entries(parts)) page = page.replace(`[[${name}]]`, () => text);
page = page.replace("<!doctype html>", `<!doctype html>\n<!-- built from ${mark.digest("hex")} -->`);
writeFileSync(here("template.html"), page);
console.log(`template.html: ${(page.length / 1024).toFixed(0)} kB`);
