// Keeps the movement smooth. Nothing here knows what is drawn.

// Moves from `at` towards `goal`. The same after a second, however many pictures are drawn in it.
export function approach(at, goal, seconds, slowness = 0.085) {
  const next = goal + (at - goal) * Math.exp(-seconds / slowness);
  return Math.abs(goal - next) < 0.0004 ? goal : next;
}

// How many points are drawn for each pixel of the page while something moves. At rest the page
// draws once more with all of them.
export class Pace {
  constructor(most) {
    this.most = most;
    this.ratio = Math.min(most, 1.5);
    this.start();
  }

  start() { [this.sum, this.count] = [0, 0]; }

  // `ms` since the picture before. Gives back whether the sharpness has changed.
  seen(ms) {
    if (this.done || ms > 80) return false; // a hiccup or a hidden page says nothing about drawing
    this.sum += ms;
    this.count += 1;
    if (this.count < 45) return false;
    const usual = this.sum / this.count;
    this.start();
    if (this.before && usual > this.before.usual * 0.94 && usual < this.before.usual * 1.06) {
      // Fewer points did not help, so something else sets the pace, perhaps the screen itself.
      this.ratio = this.before.ratio;
      this.done = true;
      return true;
    }
    if (usual < 21 || this.ratio <= 1) return false;
    // Much slower than before although less is drawn: there is more to do now. Compare from here.
    const heavier = this.before && usual >= this.before.usual * 1.06;
    this.before = { usual, ratio: heavier ? this.before.ratio : this.ratio };
    this.ratio = Math.max(1, this.ratio * 0.84);
    return true;
  }
}
