/**
 * Motion. Every movement on the page uses one curve: fast start, long gentle finish —
 * cubic-bezier(0.16, 1, 0.3, 1). Nothing bounces, snaps or overshoots.
 */

const P1X = 0.16, P1Y = 1, P2X = 0.3, P2Y = 1;

function bez(t, a, b) {
  // One axis of a cubic Bézier from (0,0) to (1,1).
  const u = 1 - t;
  return 3 * u * u * t * a + 3 * u * t * t * b + t * t * t;
}

/** cubic-bezier(0.16, 1, 0.3, 1), x in [0,1] → y in [0,1]. */
export function ease(x) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  // Solve bez_x(t) = x by bisection; 24 steps is far below a pixel.
  let lo = 0, hi = 1, t = x;
  for (let i = 0; i < 24; i++) {
    t = (lo + hi) / 2;
    if (bez(t, P1X, P2X) < x) lo = t; else hi = t;
  }
  return bez(t, P1Y, P2Y);
}

/** Eased progress of a change that starts at `start` and lasts `dur` seconds. */
export function step(time, start, dur) {
  return ease((time - start) / dur);
}

export const clamp = (x, a = 0, b = 1) => Math.min(Math.max(x, a), b);
export const lerp = (a, b, t) => a + (b - a) * t;

/**
 * A value that glides to wherever it is sent. `to(v, dur)` starts a new glide from the
 * current value, so interrupting a movement never makes it jump.
 */
/** The clock glides start from when no time is given; the page can swap in its own. */
let clock = () => performance.now() / 1000;
export const setClock = (f) => { clock = f; };

export class Glide {
  constructor(v = 0) {
    this.v = v; this.from = v; this.target = v; this.t0 = 0; this.dur = 0;
  }
  to(target, dur, now = clock()) {
    if (target === this.target && this.dur) return this;
    this.from = this.v; this.target = target; this.t0 = now; this.dur = dur;
    return this;
  }
  set(v) { this.v = this.from = this.target = v; this.dur = 0; return this; }
  tick(now) {
    if (!this.dur) return this.v;
    const k = ease((now - this.t0) / this.dur);
    this.v = lerp(this.from, this.target, k);
    if (k >= 1) { this.v = this.target; this.dur = 0; }
    return this.v;
  }
  get done() { return !this.dur; }
}
