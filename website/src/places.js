// All places of the page. They are loaded one after the other in the background, so that choosing one
// only means drawing it.

export class Places {
  // `room`: how many bytes of the graphics card the places may take together.
  constructor(stage, { small, room, told }) {
    Object.assign(this, { stage, small, room, told, known: new Map(), asked: 0, waiting: new Map(), clock: 0 });
    this.worker = new Worker("worker.js", { type: "module" });
    this.worker.onmessage = ({ data }) => this.hear(data);
    this.worker.onerror = () => {
      for (const { fail } of this.waiting.values()) fail(new Error("the part that prepares the places did not start"));
      this.waiting.clear();
    };
  }

  hear({ id, name, share, problem, about, photo, ready }) {
    if (share !== undefined) { this.told(name, share); return; }
    const { done, fail } = this.waiting.get(id);
    this.waiting.delete(id);
    if (problem) fail(new Error(problem));
    else done(this.stage.model(about, photo, ready));
  }

  // The place, ready to be drawn. The first time it is loaded and prepared.
  get(name) {
    let place = this.known.get(name);
    if (!place) {
      const id = ++this.asked;
      place = { name };
      place.model = new Promise((done, fail) => { this.waiting.set(id, { done, fail }); })
        .then((model) => { place.ready = model; return model; })
        .catch((error) => { this.known.delete(name); throw error; });
      this.known.set(name, place);
      this.worker.postMessage({ id, name, small: this.small, fine: this.stage.fine });
    }
    place.used = ++this.clock;
    return place.model;
  }

  get taken() {
    return [...this.known.values()].reduce((sum, { ready }) => sum + (ready?.bytes ?? 0), 0);
  }

  // Lets go of the places that were not used for longest, never of the one that is shown.
  tidy(shown) {
    const old = [...this.known.values()].filter((p) => p.ready && p.name !== shown).sort((a, b) => a.used - b.used);
    while (this.taken > this.room && old.length) {
      const { name, ready } = old.shift();
      ready.free();
      this.known.delete(name);
    }
  }

  // Prepares the others while there is room.
  async rest(names, shown) {
    for (const name of names) {
      if (this.taken > this.room * 0.97) return;
      if (this.known.has(name)) continue;
      try { await this.get(name); } catch { /* choosing the place tries again and says what is wrong */ }
      this.tidy(shown());
    }
  }

  // One more part of a waiting place for the graphics card. For moments in which nothing moves.
  handOver() {
    for (const { ready } of this.known.values()) if (ready && this.stage.handOver(ready)) return;
  }
}
