// Loads and prepares the places beside the page, so that the page never has to stop for it.

import { fetchScene, unpack } from "./data.js";
import { buffers, prepare } from "./prepare.js";

const files = new Map(); // the packed files of each place, so that nothing is loaded twice

function fetched(name, small) {
  if (!files.has(name)) {
    let [come, all] = [0, 0];
    files.set(name, fetchScene(name, { small, told: (more, total) => {
      come += more;
      all = total ?? all;
      if (all) postMessage({ name, share: Math.min(1, come / all) });
    } }).catch((error) => { files.delete(name); throw error; }));
  }
  return files.get(name);
}

onmessage = async ({ data: { id, name, small, fine } }) => {
  try {
    const scene = await fetched(name, small);
    const [layers, photo] = await Promise.all([unpack(scene),
      createImageBitmap(scene.photo, { imageOrientation: "none" })]);
    const ready = prepare(scene.about, layers, { small: small && !scene.halved, fine });
    postMessage({ id, name, about: scene.about, photo, ready }, [photo, ...buffers(ready)]);
  } catch (error) {
    postMessage({ id, name, problem: error.message });
  }
};
