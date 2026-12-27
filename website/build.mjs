// Puts the page into ../../website, next to the scenes from export.py.
//
//     npm ci && npm run build

import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { build } from "esbuild";

const here = (path) => new URL(path, import.meta.url).pathname;
const out = (path) => here(`../../website/${path}`);

mkdirSync(out("fonts"), { recursive: true });
await build({ entryPoints: { app: here("src/main.js"), worker: here("src/worker.js") }, outdir: out(""), bundle: true, minify: true,
  format: "esm", target: "es2022", legalComments: "eof", nodePaths: [here("node_modules")] });
await build({ entryPoints: [here("src/style.css")], outfile: out("style.css"), minify: true,
  external: ["fonts/*"], bundle: true });
copyFileSync(here("src/index.html"), out("index.html"));
const fonts = "node_modules/@fontsource";
copyFileSync(here(`${fonts}-variable/archivo/files/archivo-latin-standard-normal.woff2`), out("fonts/archivo.woff2"));
for (const weight of [400, 700]) {
  copyFileSync(here(`${fonts}/b612/files/b612-latin-${weight}-normal.woff2`), out(`fonts/b612-${weight}.woff2`));
}
writeFileSync(out("licences.txt"), [["three.js", "node_modules/three/LICENSE"], ["B612", `${fonts}/b612/LICENSE`],
  ["Archivo", `${fonts}-variable/archivo/LICENSE`]].map(([name, path]) => `${name}\n\n${readFileSync(here(path), "utf8").trim()}`)
  .join("\n\n\n"));
console.log("built", out(""));
