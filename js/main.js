/**
 * Which one — a wordless walk into the pointing system.
 *
 *   ring → (hover) → opening → story → explore → closing → ring
 *
 * One canvas, two scenes. The ring is a turning stand of recordings; clicking one lifts its
 * card square to the screen, where it is swapped — pixel for pixel — for the same photo in
 * the room scene. From there the voice plays and the photo breaks into the room, the hand,
 * the candidates, the ray and the answer. Esc, the ring icon, or the empty paper go back.
 */

import * as THREE from "../vendor/three.module.js";
import { Room, COLOURS, SWING_PHI, SWING_BACK } from "./room.js";
import { Ring } from "./ring.js";
import { Glide, step, clamp, ease, setClock } from "./ease.js";

const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const IDLE = reduced ? 0 : (2 * Math.PI) / 90;   // one turn every 90 s
const MIN_STORY = 9;                              // seconds; short clips still breathe

const canvas = document.getElementById("c");
const backBtn = document.getElementById("back");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setClearColor(COLOURS.paper, 1);
renderer.outputColorSpace = THREE.SRGBColorSpace;

const texLoader = new THREE.TextureLoader();
const loadTex = (url) => new Promise((res, rej) => texLoader.load(url, (t) => {
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  res(t);
}, undefined, rej));

// The page's clock. It stops while the tab is hidden (the browser stops drawing it then),
// so a story, a pause or a turn picks up exactly where it was when the tab comes back.
let hiddenFor = 0, hiddenAt = null, resumeAudio = false;
const now = () => (hiddenAt ?? performance.now()) / 1000 - hiddenFor;
setClock(now);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    hiddenAt = performance.now();
    resumeAudio = !!(audio && !audio.paused);
    audio?.pause();
  } else if (hiddenAt !== null) {
    hiddenFor += (performance.now() - hiddenAt) / 1000;
    hiddenAt = null;
    if (resumeAudio) audio.play().catch(() => {});
  }
});

// ── state ────────────────────────────────────────────────────────────────

let ids = [], ring = null, room = new Room(renderer);
let mode = "ring";            // which scene draws: "ring" | "room"
let state = "loading";        // loading | ring | opening | story | explore | closing | turning
let openIdx = -1;
let audio = null, audioStarted = false, storyStart = 0, storyLen = MIN_STORY;
let vel = 0, frac = 0.88;
const lift = new Glide(0), others = new Glide(1), exit = new Glide(0);
const exW = new Glide(0), offT = new Glide(0), offP = new Glide(0);
let returnAt = Infinity;      // when the room eases back to the photo after a drag

// Play on: once a story has been opened by hand, the next ones follow by themselves.
const PAUSE = 3;              // seconds on the answered photo before moving on
let auto = false, nextAt = Infinity;
let bag = [];                 // shuffled recordings still to come this round
const spin = new Glide(0);    // the ring turning a chosen card to the front
const cache = new Map();      // id → Promise<{meta, buffer, tex, act}>
let roomIds = new Set();      // recordings with a measured room (tools/build_rooms.py)

// ── loading ──────────────────────────────────────────────────────────────

function loadScene(id) {
  if (!cache.has(id)) {
    cache.set(id, (async () => {
      const meta = await (await fetch(`data/scenes/${id}.json`)).json();
      const [buffer, tex, act] = await Promise.all([
        fetch(`data/${meta.cloud.file}`).then((r) => (r.ok ? r.arrayBuffer() : null)).catch(() => null),
        loadTex(`data/${meta.image.file}`),
        roomIds.has(id) ? loadAct(id) : null,
      ]);
      return { meta, buffer, tex, act };
    })());
  }
  return cache.get(id);
}

/**
 * The room act's data: the Gemini room shell (photo + Depth Pro cloud, tools/shell_clouds.py)
 * and what RANSAC measured on it (tools/build_rooms.py).
 */
async function loadAct(id) {
  try {
    const [room, meta] = await Promise.all([
      fetch(`data/rooms/${id}.json`).then((r) => r.json()),
      fetch(`data/shell/${id}.json`).then((r) => r.json()),
    ]);
    const [labels, buffer, shellTex] = await Promise.all([
      fetch(`data/${room.labels}`).then((r) => r.arrayBuffer()),
      fetch(`data/${meta.file}`).then((r) => r.arrayBuffer()),
      loadTex(`data/shell/${id}.jpg`),
    ]);
    // Colour and material (tools/surface_looks.py); without them the act simply skips that beat.
    const looks = await fetch(`data/looks/${id}.json`, { cache: "no-cache" }).then((r) => (r.ok ? r.json() : null)).catch(() => null);
    return { room, labels, shell: { meta, buffer }, shellTex, looks };
  } catch {
    return null;              // no room act: the story ends on the answer, as before
  }
}

// The hand tracker found the wrong hand here (the reflection in the mirror), so the hand,
// fingertip and ray would all point from the mirror. Left out of the ring.
const WRONG_HAND = new Set(["wardrobe_06"]);

async function boot() {
  roomIds = new Set((await fetch("data/rooms/index.json").then((r) => r.json()).catch(() => ({ rooms: [] }))).rooms);
  ids = (await (await fetch("data/story.json")).json()).ok_aabb.filter((id) => !WRONG_HAND.has(id));
  const thumbs = await Promise.all(ids.map((id) => loadTex(`data/thumbs/${id}.jpg`)));
  const r = new Ring(renderer, ids, thumbs);
  r.thumbs = thumbs;
  // The cards arrive one after another around the ring, rising a little.
  const t0 = now() + 0.3;
  r.cards.forEach((c) => { c.appearAt = t0 + c.i * 0.03; c.hoverG = new Glide(0); });
  ring = r;
  resize();
  state = "ring";
  vel = IDLE;

  // Load every room in the background, front of the ring first, one at a time.
  const order = [...ids.keys()].sort((a, b) => Math.min(a, ids.length - a) - Math.min(b, ids.length - b));
  for (const i of order) await loadScene(ids[i]).catch(() => {});
}

// ── layout ───────────────────────────────────────────────────────────────

function resize() {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(w, h, false);
  // The photo frame: as tall as the 6% margins allow, 3:4.
  frac = Math.min(0.88, (0.88 * w * 4) / 3 / h);
  ring?.resize(w, h);
  room.resize(w, h, frac);
}
window.addEventListener("resize", resize);

function frameRect() {
  const w = window.innerWidth, h = window.innerHeight;
  const fh = frac * h, fw = (fh * 3) / 4;
  return { x: (w - fw) / 2, y: (h - fh) / 2, w: fw, h: fh };
}

// ── open / close ─────────────────────────────────────────────────────────

async function open(i) {
  if (state !== "ring") return;
  state = "opening";
  openIdx = i;
  const t = now();
  for (const c of ring.cards) c.hoverG.to(0, 0.6, t);
  lift.to(1, 1.2, t);
  others.to(0, 0.8, t);
  canvas.style.cursor = "default";

  // Created inside the first click, so the browser lets it play later. Every story after
  // that reuses the same element.
  audio = audio || new Audio();
  audio.preload = "auto";
  audioStarted = false;

  const data = await loadScene(ids[i]).catch(() => null);
  if (state !== "opening" || openIdx !== i || !data) return;
  audio.src = `data/${data.meta.audio}`;
  // The card takes the full photo before it lands, so the hand-over is invisible.
  ring.cards[i].mat.map = data.tex;
  ring.cards[i].mat.needsUpdate = true;
  // Photos are only roughly 3:4; the landed card takes the photo's own shape.
  const ar = data.meta.image.w / data.meta.image.h / 0.75;
  ring.cards[i].front.scale.x = ring.cards[i].back.scale.x = ar;

  await until(() => lift.done || state !== "opening");
  if (state !== "opening") return;

  room.load(data.meta, data.buffer, data.tex, data.act);
  room.resize(window.innerWidth, window.innerHeight, frac);
  mode = "room";
  startStory();
  backBtn.classList.add("show");
}

function startStory() {
  state = "story";
  storyStart = now() + 0.6;     // hold on the photo for a moment
  audioStarted = false;
  storyLen = MIN_STORY;
  if (audio) { audio.pause(); audio.currentTime = 0; audio.volume = 1; }
  exit.set(0); exW.set(0); offT.set(0); offP.set(0);
  returnAt = Infinity;
  nextAt = Infinity;
}

/** `playOn`: going back to the ring only to move on to the next story. */
function close(playOn = false) {
  if (!playOn) { auto = false; backBtn.classList.remove("show"); }
  if (state === "turning") { state = "ring"; vel = 0; return; }
  if (!["opening", "story", "explore"].includes(state)) return;
  const t = now();
  fadeOutAudio();

  if (mode === "ring") {          // still gliding in: just glide back
    state = "closing";
    lift.to(0, 1.0, t);
    others.to(1, 0.8, t);
    after(1.0, finishClose);
    return;
  }

  state = "closing";
  exit.to(1, 0.8, t);
  after(0.8, () => {
    // Swap back to the ring, with the card exactly where the photo is.
    mode = "ring";
    ring.rot = ring.frontAngle(openIdx);
    vel = 0;
    lift.set(1).to(0, 1.0);
    others.set(0);
    after(0.2, () => others.to(1, 0.8));
    after(1.0, finishClose);
  });
}

function finishClose() {
  const c = ring.cards[openIdx];
  if (c) {
    c.mat.map = ring.thumbs[openIdx]; c.mat.needsUpdate = true;
    c.front.scale.x = c.back.scale.x = 1;
  }
  const was = openIdx;
  openIdx = -1;
  state = "ring";
  room.clear();
  if (auto) turnToNext(was);
}

/** A random recording that hasn't played this round; never the one just shown. */
function pickNext(was) {
  if (!bag.length) {
    bag = [...ids.keys()].filter((i) => i !== was);
    for (let k = bag.length - 1; k > 0; k--) {
      const j = Math.floor(Math.random() * (k + 1));
      [bag[k], bag[j]] = [bag[j], bag[k]];
    }
  }
  return bag.pop();
}

/** Turn the ring, the way it already spins, until the next card is at the front; open it. */
function turnToNext(was) {
  const i = pickNext(was);
  const full = 2 * Math.PI;
  const ahead = (((ring.frontAngle(i) - ring.rot) % full) + full) % full;
  const dur = 1.6 + ahead * 0.45;
  state = "turning";
  vel = 0;
  spin.set(ring.rot).to(ring.rot + ahead, dur);
  after(dur + 0.4, () => {
    if (state !== "turning" || !auto) return;
    state = "ring";
    open(i);
  });
}

function fadeOutAudio() {
  const a = audio;
  if (!a) return;
  const v0 = a.volume, t0 = now();
  const tick = () => {
    const k = clamp((now() - t0) / 0.4);
    a.volume = v0 * (1 - k);
    if (k < 1) requestAnimationFrame(tick); else a.pause();
  };
  tick();
}

// Delayed steps run on the page's clock, from the frame loop.
const timers = [];
const after = (s, fn) => timers.push({ at: now() + s, fn });
const until = (cond) => new Promise((res) => {
  const poll = () => (cond() ? res() : requestAnimationFrame(poll));
  poll();
});

// ── the story, as a function of time ─────────────────────────────────────

/** Every channel of the room at story time t (seconds since the voice began). */
function storyState(t, T) {
  // The demo-story moments, paced to the voice: each lands before the next begins.
  const at = (f) => f * T;
  const prog = (from, len) => clamp((t - at(from)) / at(len));
  const m = reduced ? 0 : 1;
  const side = room.side || 1;

  const dim = step(t, at(0.03), 1.2);                     // 2  the photo dims round the hand
  const dots = prog(0.07, 0.10);                          // 3  hand dots, wrist → fingertip
  const bones = ease(prog(0.15, 0.11));                   // 4  finger lines draw outwards
  const tip = step(t, at(0.26), 0.9);                     //    …and the fingertip is ringed
  const toRoom = step(t, at(0.32), 1.6);                  // 5  the photo cracks into the room
  const orbit = 0.75 * step(t, at(0.34), 2.2) + 0.25 * step(t, at(0.62), 1.8);
  const settle = step(t, at(0.88), 1.4);                  // 10 back to the photo
  const live = 1 - settle;

  return {
    photo: 1 - toRoom * live,
    cloud: toRoom * live,
    depth: toRoom * live,
    dim: dim * (1 - toRoom),
    theta: m * side * (room.swing || 14) * orbit * live,  //    a turn towards the pointing side
    phi: m * SWING_PHI * orbit * live,
    back: m * SWING_BACK * (room.flatD || 2.5) * orbit * live,
    hand: 1 - settle,
    dots, bones, tip,
    cand: step(t, at(0.44), 1.6) * live,                  // 6  the rest of the room recedes
    boxes: prog(0.48, 0.16),                              // 7  outlines draw in, left to right
    ray: step(t, at(0.64), 1.8),                          // 8  the ray, from the eye through the hand
    rayFade: 1 - step(t, at(0.88), 0.8),
    leaf: step(t, at(0.77), 1.4),                         // 9  the answer turns leaf
    others: step(t, at(0.77), 0.9),
    overlay: 1,
  };
}

// ── the room act ─────────────────────────────────────────────────────────

/** When the act starts, in story time: once the answer has settled on the photo. */
const actStart = (T) => 0.88 * T + 1.6;

/**
 * The room, measured. No voice; it runs on its own clock (t = seconds into the act):
 *   reopen   the answered photo opens back into points, and the furniture leaves
 *   shell    back to the photo's view; the points give way to Gemini's empty room shell
 *   crack    the shell photo breaks into its own points (Depth Pro), and the camera turns
 *   ransac   each surface in turn: flicker (random tries), then snap flat and take its tint
 *   trace    each surface's outline draws in
 *   measure  each wall's width and height, then every surface's area
 *   look     Gemini reads each surface's colour and material: a scan across the walls, then
 *            a swatch, its hex and the material join a table beside the room; the floor
 *            and ceiling follow, quicker; then the room repaints itself in those colours
 *   plan     the camera rises to look straight down; the walls fold into a floor plan
 *   return   down again, into the shell photo, and back to the original photo
 */
function actTimes(A) {
  const n = A.planes.length, M = A.measures.length, K = A.rows.length;
  const R = 7.2, Tt = R + 0.6 * n + 0.8, Tm = Tt + 0.35 * n + 0.8, Tc = Tm + 0.25 * M + 1.2;
  // The first surface is shown at full length, the rest quicker; then the repaint.
  const look = A.rows.map((_, k) => (k === 0 ? LOOK_FULL : LOOK_QUICK));
  const Tr = Tc + look.reduce((x, y) => x + y, 0);
  const Tp = K ? Tr + 2.0 : Tm + 0.25 * M + 1.5;
  const Tb = Tp + 2.6 + 3.2 + 1.4;
  return { R, Tt, Tm, Tc, Tr, look, Tp, Tb, L: Tb + 3.4 };
}
const LOOK_FULL = 3.6, LOOK_QUICK = 2.0;

/** One surface's look, from its start: focus, Gemini's scan, then its row in the table. */
function lookState(t, t0, full) {
  const scanAt = t0 + 0.35, scanLen = full ? 1.3 : 0.75, done = scanAt + scanLen;
  return {
    focus: step(t, t0, 0.4) * (1 - step(t, t0 + (full ? LOOK_FULL : LOOK_QUICK) - 0.15, 0.4)),
    scan: clamp((t - scanAt) / scanLen),
    leader: ease(clamp((t - done + 0.1) / 0.5)),
    swatch: step(t, done + 0.2, 0.4),
    hex: clamp((t - done - 0.45) / (full ? 0.6 : 0.35)),
    material: step(t, done + (full ? 1.15 : 0.75), 0.5),
  };
}

function actState(t, s) {
  const A = room.act, n = A.planes.length;
  const { R, Tt, Tm, Tc, Tr, look, Tp, Tb } = actTimes(A);
  const m = reduced ? 0 : 1;
  const span = (from, len) => ease(clamp((t - from) / len));

  // The original room: open, empty it, then settle back on the photo's view.
  const open = step(t, 0, 1.6), settle = step(t, 2.4, 1.6);
  const fade = step(t, 2.9, 1.2);                    // the shell photo comes up underneath
  // The shell: as a photo first, then cracked open into its own points; at the end the
  // reverse, and the original photo comes back over it.
  const crack = step(t, 5.0, 1.6), close = step(t, Tb, 1.6), home = step(t, Tb + 1.6, 1.4);
  const shellCloud = crack * (1 - close);
  const turn1 = step(t, 0.2, 2.0) * (1 - settle), turn2 = step(t, 5.2, 2.4) * (1 - close);

  s.photo = (1 - open) + home;
  // The points themselves leave one by one (the dissolve below); this only tidies up after.
  s.cloud = open * (1 - step(t, 4.6, 0.6));
  s.depth = open * (1 - settle);
  s.dim = 0; s.hand = 0; s.cand = 0; s.rayFade = 0;
  s.boxFade = 1 - step(t, 0, 0.9);
  // Higher and further back on the shell, looking down a little: the floor shows.
  s.theta = m * (room.side || 1) * (8 * turn1 + 10 * turn2);
  s.phi = m * (5 * turn1 + 10 * turn2);
  s.back = m * (room.flatD || 2.5) * (0.06 * turn1 + 0.15 * turn2);
  s.act = {
    live: 1 - home,
    draw: 1 - step(t, Tb - 0.4, 0.8),
    // Furniture flickers and dissolves, then the rest of the store room, into the shell.
    empty: clamp((t - 0.8) / 1.6),
    flickFurn: step(t, 0.6, 0.3) * (1 - step(t, 2.2, 0.5)),
    dissolve: clamp((t - 2.8) / 1.6),
    flickRest: step(t, 2.6, 0.3) * (1 - step(t, 4.2, 0.5)),
    shellPhoto: fade * (1 - shellCloud) * (1 - home),
    shellCloud,
    shellDepth: shellCloud,
    leftovers: step(t, R + 0.6 * n, 0.8),
    tick: t,
    flick: A.planes.map((_, k) => step(t, R + 0.6 * k, 0.3) * (1 - step(t, R + 0.6 * k + 0.8, 0.4))),
    snap: A.planes.map((_, k) => step(t, R + 0.6 * k + 0.75, 1.0)),
    trace: A.planes.map((_, k) => span(Tt + 0.35 * k, 1.1)),
    meas: A.measures.map((_, j) => span(Tm + 0.25 * j, 0.9)),
    label: A.measures.map((M_, j) => step(t, Tm + 0.25 * j + (M_.line ? 0.6 : 0), 0.6)),
    plan: step(t, Tp, 2.6) * (1 - step(t, Tp + 5.8, 2.2)),
    walls: span(Tp + 1.2, 1.4),
    looks: A.rows.map((_, k) => lookState(t, Tc + look.slice(0, k).reduce((x, y) => x + y, 0), k === 0)),
    recolour: step(t, Tr - 0.1, 1.4),
    lookDim: A.rows.length ? step(t, Tc, 0.5) * (1 - step(t, Tp, 0.8)) : 0,
    table: 1 - step(t, Tp, 1.0),
  };
  return s;
}

/** The whole story's length, in story time: to the answer, or to the end of the room act. */
function storyEnd(T) {
  if (!room.act) return T + 1.4;
  return actStart(T) + actTimes(room.act).L + 0.3;
}

// ── input ────────────────────────────────────────────────────────────────

const ndc = new THREE.Vector2(9, 9);
let pointerIn = false, drag = null;

canvas.addEventListener("pointermove", (e) => {
  pointerIn = e.pointerType === "mouse";
  ndc.set((e.clientX / window.innerWidth) * 2 - 1, -(e.clientY / window.innerHeight) * 2 + 1);
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.moved = Math.max(drag.moved, Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0));
  drag.x = e.clientX; drag.y = e.clientY;
  const dt = Math.max(now() - drag.t, 1 / 240);
  drag.t = now();

  if (state === "ring" && drag.moved > 6) {
    const k = 0.006;
    ring.rot += dx * k;
    vel = clamp((dx * k) / dt, -2, 2);
  } else if (state === "explore" && drag.moved > 6) {
    offT.set(clamp(offT.v - dx * 0.15, -34, 34));
    offP.set(clamp(offP.v + dy * 0.12, -17, 17));
    exW.to(1, 0.6);
    returnAt = Infinity;
    nextAt = Infinity;            // looking around: wait for them
  }
});

canvas.addEventListener("pointerleave", () => { pointerIn = false; ndc.set(9, 9); });

canvas.addEventListener("pointerdown", (e) => {
  canvas.setPointerCapture(e.pointerId);
  drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, t: now(), moved: 0 };
});

canvas.addEventListener("pointerup", (e) => {
  const d = drag;
  drag = null;
  if (!d) return;
  if (d.moved > 6) {
    if (state === "explore") { returnAt = now() + 2; nextAt = returnAt + 1.4 + PAUSE; }
    return;
  }
  // A click.
  if (state === "ring" || state === "turning") {
    const v = new THREE.Vector2((e.clientX / window.innerWidth) * 2 - 1, -(e.clientY / window.innerHeight) * 2 + 1);
    const i = ring.pick(v);
    if (i >= 0) {
      state = "ring";
      auto = true;
      bag = bag.filter((k) => k !== i);
      open(i);
    }
  } else if (["story", "explore", "opening"].includes(state)) {
    const r = frameRect();
    const inside = e.clientX >= r.x && e.clientX <= r.x + r.w && e.clientY >= r.y && e.clientY <= r.y + r.h;
    if (!inside) close();
  }
});

backBtn.addEventListener("click", () => close());

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") close();
  if (e.code === "Space" && (state === "story" || state === "explore")) {
    e.preventDefault();
    startStory();
  }
});

// ── frame loop ───────────────────────────────────────────────────────────

let last = now();
function frame() {
  requestAnimationFrame(frame);
  const t = now(), dt = Math.min(t - last, 0.1);
  last = t;
  for (let k = timers.length - 1; k >= 0; k--) {
    if (timers[k].at <= t) timers.splice(k, 1)[0].fn();
  }
  for (const g of [lift, others, exit, exW, offT, offP, spin]) g.tick(t);

  if (ring) {
    // Hover: only on the ring, only with a mouse, never while dragging.
    let hovered = -1;
    if (state === "ring" && pointerIn && !(drag && drag.moved > 6)) hovered = ring.pick(ndc);
    for (const c of ring.cards) {
      c.hoverG.to(c.i === hovered ? 1 : 0, c.i === hovered ? 0.9 : 0.6, t);
      c.hover = c.hoverG.tick(t);
      c.appear = step(t, c.appearAt, 0.9);
    }
    if (state === "ring") canvas.style.cursor = hovered >= 0 ? "pointer" : "default";

    // The ring turns by itself; hovering slows it to a tenth; dragging takes over.
    const target = state === "ring" ? IDLE * (hovered >= 0 ? 0.1 : 1) : 0;
    if (state === "turning") {
      ring.rot = spin.v;
    } else if (!(drag && drag.moved > 6 && state === "ring")) {
      vel += (target - vel) * (1 - Math.exp(-dt / 0.45));
      ring.rot += vel * dt;
    }
    ring.update({ open: openIdx, lift: lift.v, others: others.v, frac });
  }

  if (mode === "room") {
    const st = (state === "story" || state === "explore" || state === "closing");
    let ts = t - storyStart;
    if (state === "story" && ts >= 0 && !audioStarted && audio) {
      audioStarted = true;
      audio.play().catch(() => {});
    }
    if (audio && isFinite(audio.duration)) storyLen = Math.max(audio.duration, MIN_STORY);
    if (state === "story" && ts > storyEnd(storyLen)) {
      state = "explore";
      nextAt = t + PAUSE;
    }
    if (auto && state === "explore" && t > nextAt && !drag) close(true);

    const s = storyState(Math.max(ts, -1), storyLen);
    if (!st) Object.assign(s, storyState(-1, storyLen));
    const ta = ts - actStart(storyLen);
    if (st && room.act && ta > 0 && state !== "explore") actState(ta, s);

    // Dragging after the story: the photo opens back into points and turns, gently.
    if (returnAt < t) { exW.to(0, 1.4, t); offT.to(0, 1.4, t); offP.to(0, 1.4, t); returnAt = Infinity; }
    const w = exW.v;
    s.cloud = Math.max(s.cloud, w);
    s.depth = Math.max(s.depth, w);
    s.photo = Math.min(s.photo, 1 - w);
    s.rayFade = Math.max(s.rayFade, w);
    s.theta += offT.v;
    s.phi += offP.v;

    // Going back: settle on the photo and let go of everything drawn on it.
    const x = exit.v;
    if (x > 0) {
      s.theta *= 1 - x; s.phi *= 1 - x; s.back *= 1 - x;
      s.depth *= 1 - x; s.cloud *= 1 - x;
      s.photo = s.photo + (1 - s.photo) * x;
      s.overlay = 1 - x;
      if (s.act) s.act.plan *= 1 - x;
    }
    room.update(s);
    renderer.render(room.scene, room.camera);
    canvas.style.cursor = state === "explore" ? "grab" : "default";
  } else if (ring) {
    renderer.render(ring.scene, ring.camera);
  }
}

boot();
frame();

// For automated checks only: lets a test find a card on screen. Not used by the page.
window.__world = {
  state: () => state,
  room: () => room,
  open: () => openIdx,
  go: (id) => { const i = ids.indexOf(id); if (state === "ring" && i >= 0) { auto = true; open(i); } },
  audio: () => audio && { paused: audio.paused, t: audio.currentTime, src: audio.src.split('/').pop() },
  cardXY(i) {
    const v = ring.cards[i].group.getWorldPosition(new THREE.Vector3()).project(ring.camera);
    return [(v.x + 1) / 2 * window.innerWidth, (1 - v.y) / 2 * window.innerHeight];
  },
};
