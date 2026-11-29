/**
 * The world behind one photograph: the point cloud, the hand, the axis-aligned candidate
 * boxes and the pointing ray, drawn on paper.
 *
 * The cloud is the photo's own pixels lifted through the camera's real intrinsics, so from
 * the origin (looking down −z, fov = 2·atan(h/2f)) it lands on the photo pixel for pixel.
 * "Flattening" pushes every point along its own line of sight onto one plane — invisible
 * from the origin, which is why the photo can dissolve into the room and back seamlessly.
 *
 * Nothing in here keeps time. `update(state)` draws whatever the caller hands it.
 */

import * as THREE from "../vendor/three.module.js";
import { ease, clamp } from "./ease.js";

const DEG = Math.PI / 180;
const GATE = 6.0;               // metres; the depth the pipeline itself reasons within
// The camera's turn into the room: degrees sideways, degrees up, pull-back as a share of the
// room's middle distance. The sideways turn is trimmed per recording by _fitSwing().
export const SWING = 14, SWING_PHI = 4, SWING_BACK = 0.06;

export const COLOURS = {
  paper: 0xf4f1ea,
  ink: 0x1c1c1a,
  stone: 0x8c887f,
  hairline: 0xdad5c9,
  amber: 0xf2a33a,
  leaf: 0x3e9a6a,
};

const POINT_VERT = /* glsl */ `
  attribute vec3 aCol;
  attribute float aRand, aObj, aPlane;

  uniform float uSize, uHalfH, uSpacing;
  uniform float uDepth, uFlatD;
  uniform float uCand, uPickId, uPick;
  uniform vec3  uPaper, uLeaf, uInk;

  // The room act. Up to eight surfaces: plane (n, d), tint, and per-surface progress.
  uniform vec4  uPl[8];
  uniform vec3  uTint[8];
  uniform float uSnap[8], uFlick[8], uHide[8];
  uniform float uTick, uEmpty, uPlan;
  uniform float uFlickFurn, uDissolve, uFlickRest, uFaint;
  uniform vec4  uFloor;
  // Colour and material: Gemini's scan across a surface (an amber band along its own axis),
  // the other surfaces dimmed meanwhile, and at the end each surface in Gemini's colour.
  uniform vec4  uScanAx[8];
  uniform float uScan[8], uScanLen[8], uDim[8];
  uniform vec3  uLook[8], uAmber;
  uniform float uRecol;

  varying vec3 vCol;
  varying float vA;

  void main() {
    // Faded a little: a memory of the room, not a scan of it.
    vec3 c = aCol;
    float lum = dot(c, vec3(0.299, 0.587, 0.114));
    c = mix(vec3(lum), c, 0.85);

    // "What they could mean": the room behind the candidates recedes into the paper.
    float isCand = step(aObj, 254.5);
    c = mix(c, mix(mix(c, uPaper, 0.6), c, isCand), uCand);
    // "The answer": the chosen object picks up a little leaf.
    float isPick = 1.0 - step(0.5, abs(aObj - uPickId));
    c = mix(c, mix(c, uLeaf, 0.35), uPick * isPick);

    // The room act. Furniture goes first; what is left is tested against planes (RANSAC's
    // random tries show as flicker), then snaps flat onto its surface and takes its tint.
    vec3 pos = position;
    float a = 1.0;
    // The flicker: twelve times a second, a random ~45% of the flickering points go ink.
    float h = fract(sin(aRand * 91.7 + floor(uTick * 12.0) * 7.13) * 43758.5453);
    int s = int(aPlane + 0.5);
    if (s < 8) {
      vec4 pl = uPl[s];
      float snap = uSnap[s];
      pos -= (dot(pl.xyz, position) + pl.w) * pl.xyz * snap;
      float sc = uScan[s];
      float x = (dot(uScanAx[s].xyz, pos) + uScanAx[s].w) / uScanLen[s];
      float band = smoothstep(0.0, 0.06, sc) * (1.0 - smoothstep(0.94, 1.0, sc))
                 * (1.0 - smoothstep(0.0, 0.045, abs(x - sc)));
      // The plan: everything folds down onto the floor, so each wall becomes its footprint.
      pos -= (dot(uFloor.xyz, pos) + uFloor.w) * uFloor.xyz * uPlan;
      c = mix(c, uInk, 0.6 * uFlick[s] * step(0.55, h));
      c = mix(c, uTint[s], 0.6 * snap);
      c = mix(c, uLook[s], 0.92 * uRecol);
      c = mix(c, uAmber, 0.9 * band);
      a *= 1.0 - 0.72 * uDim[s];
      a *= 1.0 - uHide[s];
    } else {
      // The store room emptying: first the furniture flickers and goes, point by point,
      // each at its own moment; then the rest of the room does the same, into Gemini's shell.
      float gone = mix(uDissolve, uEmpty, isCand);
      c = mix(c, uInk, 0.6 * mix(uFlickRest, uFlickFurn, isCand) * step(0.55, h));
      a *= 1.0 - smoothstep(aRand * 0.85, aRand * 0.85 + 0.15, gone);
      // The shell's own leftovers (not floor, wall or ceiling) stay faint once measured.
      a *= 1.0 - 0.8 * uFaint;
      a *= 1.0 - uPlan;
    }
    vCol = c;
    vA = a;

    // Each point eases from the photo plane to its own depth, a little out of step with
    // its neighbours, so the picture cracks open rather than sliding as one sheet.
    vec3 onPlane = pos * (uFlatD / max(-pos.z, 0.01));
    float k = clamp(uDepth * 1.35 - aRand * 0.35, 0.0, 1.0);
    k = 1.0 - pow(2.0, -10.0 * k);
    vec3 p = mix(onPlane, pos, k);

    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    // Grid points sit uSpacing radians apart as seen from the origin, so a disc of radius
    // uSpacing·|p| sits flush with its neighbours at any distance.
    float world = uSpacing * length(p) * uSize;
    gl_PointSize = max(world * projectionMatrix[1][1] * uHalfH / max(-mv.z, 0.05), 1.0);
    gl_Position = projectionMatrix * mv;
  }
`;

const POINT_FRAG = /* glsl */ `
  uniform float uOpacity;
  varying vec3 vCol;
  varying float vA;
  void main() {
    // Round and soft-edged: dust, not pixels.
    vec2 d = gl_PointCoord - vec2(0.5);
    float r2 = dot(d, d);
    if (r2 > 0.25 || vA < 0.003) discard;
    gl_FragColor = vec4(vCol, vA * uOpacity * (1.0 - smoothstep(0.14, 0.25, r2)));
  }
`;

// Hand dots: amber discs with a thin paper ring, a constant size on screen.
const DOT_VERT = /* glsl */ `
  attribute float aSize, aK;
  uniform float uPx, uProg;
  varying float vOn;
  void main() {
    // Wrist first, fingertip last: each dot has its own short window in the sweep.
    float x = clamp(uProg * 1.6 - aK / 24.0 * 0.6, 0.0, 1.0);
    vOn = x * x * (3.0 - 2.0 * x);
    gl_PointSize = aSize * uPx * (0.6 + 0.4 * vOn);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;
const DOT_FRAG = /* glsl */ `
  uniform vec3 uAmber, uPaper;
  uniform float uOpacity;
  varying float vOn;
  void main() {
    float r = length(gl_PointCoord - vec2(0.5)) * 2.0;
    if (r > 1.0) discard;
    vec3 c = mix(uAmber, uPaper, smoothstep(0.62, 0.70, r));
    float a = 1.0 - smoothstep(0.90, 1.0, r);
    gl_FragColor = vec4(c, a * uOpacity * vOn);
  }
`;

// Finger lines: a dense chain of soft white discs, so they keep a steady width in any view
// and can be drawn from the wrist outwards by revealing the chain.
const BONE_VERT = /* glsl */ `
  attribute float aAlong;
  uniform float uPx;
  varying float vAlong;
  void main() {
    vAlong = aAlong;
    gl_PointSize = 3.4 * uPx;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;
const BONE_FRAG = /* glsl */ `
  uniform float uReveal, uOpacity;
  uniform vec3 uInk;
  varying float vAlong;
  void main() {
    if (vAlong > uReveal) discard;
    float r = length(gl_PointCoord - vec2(0.5)) * 2.0;
    if (r > 1.0) discard;
    // White, with the faintest ink edge so the line still reads on paper.
    vec3 c = mix(vec3(1.0), uInk, smoothstep(0.55, 0.95, r) * 0.5);
    gl_FragColor = vec4(c, uOpacity * 0.9 * (1.0 - smoothstep(0.8, 1.0, r)));
  }
`;

// The fingertip ring: an amber circle drawn around the pointing fingertip.
const RING_FRAG = /* glsl */ `
  uniform vec3 uAmber;
  uniform float uOpacity, uGrow;
  void main() {
    float r = length(gl_PointCoord - vec2(0.5)) * 2.0;
    float R = mix(0.55, 0.86, uGrow);
    float a = 1.0 - smoothstep(0.0, 0.07, abs(r - R) - 0.05);
    gl_FragColor = vec4(uAmber, a * uOpacity);
  }
`;

// The spotlight: the photo dims to ink everywhere but around the fingertip.
const SPOT_VERT = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;
const SPOT_FRAG = /* glsl */ `
  uniform vec2 uTip, uAspect;
  uniform float uR, uOpacity;
  uniform vec3 uInk;
  varying vec2 vUv;
  void main() {
    float d = length((vUv - uTip) * uAspect);
    gl_FragColor = vec4(uInk, uOpacity * 0.5 * smoothstep(0.14 * uR, 0.38 * uR, d));
  }
`;

// Box edges that draw themselves in: each edge carries its index + 0..1 along its length.
const EDGE_VERT = /* glsl */ `
  attribute float aE;
  varying float vE;
  void main() {
    vE = aE;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;
const EDGE_FRAG = /* glsl */ `
  uniform vec3 uColor;
  uniform float uOpacity, uReveal;
  varying float vE;
  void main() {
    if (vE > uReveal * 12.0) discard;
    gl_FragColor = vec4(uColor, uOpacity);
  }
`;

// Ink lines for the room act (outlines, measuring lines, the plan): a dense chain of
// discs, so they keep a steady width from any angle and can be drawn in along their length.
const CHAIN_VERT = /* glsl */ `
  attribute float aAlong;
  uniform float uPx, uSize;
  varying float vAlong;
  void main() {
    vAlong = aAlong;
    gl_PointSize = uSize * uPx;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;
const CHAIN_FRAG = /* glsl */ `
  uniform float uReveal, uOpacity;
  uniform vec3 uColor;
  varying float vAlong;
  void main() {
    if (vAlong > uReveal) discard;
    float r = length(gl_PointCoord - vec2(0.5)) * 2.0;
    if (r > 1.0) discard;
    gl_FragColor = vec4(uColor, uOpacity * (1.0 - smoothstep(0.7, 1.0, r)));
  }
`;

// Surface tints: quiet steps of the paper palette, so the room reads as a model, not a scan.
const TINTS = { floor: 0xb9b2a3, wall: [0xd9d3c5, 0xc9c2b2, 0xe3ded2, 0xcfc8b9], ceiling: 0xeceae3 };

// The finger chains MediaPipe defines: wrist out along each finger.
const FINGERS = [
  [0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12],
  [0, 13, 14, 15, 16], [0, 17, 18, 19, 20],
];
const PER_BONE = 48;

// Shader colours are written straight to the screen, so they are given as plain sRGB.
const plain = (hex) => new THREE.Color().setHex(hex, THREE.LinearSRGBColorSpace);

export class Room {
  constructor(renderer) {
    this.renderer = renderer;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.03, 60);
    this.photo = null;
    this.cloud = null;
    this.dots = null;
    this.boxes = [];
    this.ray = null;
    this.group = new THREE.Group();     // boxes + ray + dots: everything drawn on the photo
    this.scene.add(this.group);
    this.actGroup = new THREE.Group();  // the room act: outlines, measurements, the plan
    this.scene.add(this.actGroup);
    this.act = null;
    this.pivot = new THREE.Vector3(0, 0, -2.5);
    this.frameFrac = 0.88;
  }

  // ── layout ───────────────────────────────────────────────────────────────

  /** The photo fills `frameFrac` of the canvas height, centred. */
  resize(w, h, frameFrac) {
    this.frameFrac = frameFrac;
    this.camera.aspect = w / h;
    this._fov();
    this._fitSwing();
    const H = this.renderer.domElement.height;
    if (this.uniforms) this.uniforms.uHalfH.value = H / 2;
    if (this.shellU) this.shellU.uHalfH.value = H / 2;
    for (const o of [this.dots, this.bones, this.tipRing]) {
      if (o) o.material.uniforms.uPx.value = this.renderer.getPixelRatio();
    }
  }

  _fov() {
    if (!this.meta) return;
    const { h } = this.meta.image, { f } = this.meta.intr;
    this.camera.fov = 2 * Math.atan(h / (2 * f) / this.frameFrac) / DEG;
    this.camera.updateProjectionMatrix();
  }

  // ── loading ──────────────────────────────────────────────────────────────

  /** One recording. `buffer` may be null if its cloud failed to load: the photo stays flat. */
  load(meta, buffer, photoTex, act = null) {
    this.clear();
    this.meta = meta;
    this._fov();

    const { f, cx, cy } = meta.intr;
    const { w, h } = meta.image;

    this.flatD = 2.5;
    this.pivot.set(0, 0, -this.flatD);
    let raw = null;
    if (buffer) raw = this._buildCloud(buffer, meta.cloud, f);
    const D = this.flatD;

    // The photograph, as a plane exactly filling the view from the origin.
    const plane = new THREE.Mesh(
      new THREE.PlaneGeometry((w * D) / f, (h * D) / f),
      new THREE.MeshBasicMaterial({ map: photoTex, transparent: true, depthTest: false, depthWrite: false }),
    );
    plane.position.set(((w / 2 - cx) * D) / f, ((cy - h / 2) * D) / f, -D);
    plane.renderOrder = -1;
    this.scene.add(plane);
    this.photo = plane;

    // The spotlight, laid over the photo: ink everywhere but around the fingertip.
    const [tu, tv] = meta.hand.tip;
    const far = Math.max(...[[0, 0], [w, 0], [0, h], [w, h]].map(([x, y]) => Math.hypot(x - tu, y - tv)));
    this.spot = new THREE.Mesh(plane.geometry, new THREE.ShaderMaterial({
      uniforms: {
        uTip: { value: new THREE.Vector2(tu / w, 1 - tv / h) },
        uAspect: { value: new THREE.Vector2(1, h / w) },
        uR: { value: far / w },
        uInk: { value: plain(COLOURS.ink) },
        uOpacity: { value: 0 },
      },
      vertexShader: SPOT_VERT, fragmentShader: SPOT_FRAG,
      transparent: true, depthTest: false, depthWrite: false,
    }));
    this.spot.position.copy(plane.position);
    this.spot.renderOrder = -0.5;
    this.scene.add(this.spot);

    const dir = new THREE.Vector3(...meta.ray.dir).normalize();
    this.side = dir.x >= 0 ? -1 : 1;   // swing away from the pointing side: the ray reads side-on

    this._buildHand(meta, raw);

    const cond = meta.conditions.trimmed;
    const pick = cond.picks.aabb.fused.index;
    if (this.uniforms) this.uniforms.uPickId.value = pick;
    this._buildBoxes(cond.objects, pick);
    this._buildRay(dir, cond.objects.find((o) => o.i === pick));
    this._fitSwing();
    if (act && this.cloud && act.shell) this._buildAct(act);
  }

  // ── the room act ─────────────────────────────────────────────────────────

  /**
   * Floor, walls and ceiling, as tools/build_rooms.py measured them: which points belong to
   * which surface, each surface's traced outline, the measuring lines, and the floor plan.
   */
  _buildAct({ room, labels: labelBuf, shell, shellTex, looks }) {
    // The room shell: Gemini's empty room, as a photo and as its own cloud (Depth Pro).
    this._buildCloud(shell.buffer, shell.meta, this.meta.intr.f, true);
    this.shellPhoto = new THREE.Mesh(this.photo.geometry, new THREE.MeshBasicMaterial({
      map: shellTex, transparent: true, opacity: 0, depthTest: false, depthWrite: false,
    }));
    this.shellPhoto.position.copy(this.photo.position);
    this.shellPhoto.renderOrder = -0.9;
    this.shellPhoto.visible = false;
    this.scene.add(this.shellPhoto);

    const labels = new Uint8Array(labelBuf);
    const aPlane = this.shell.geometry.attributes.aPlane.array;
    this.shellKeep.forEach((i, j) => { aPlane[j] = labels[i]; });
    this.shell.geometry.attributes.aPlane.needsUpdate = true;

    const u = this.shellU;
    u.uFloor.value.set(...room.planes[0].n, room.planes[0].d);
    let w = 0;
    const planes = room.planes.slice(0, 8).map((pl, k) => {
      u.uPl.value[k].set(...pl.n, pl.d);
      const hex = pl.kind === "wall" ? TINTS.wall[w++ % TINTS.wall.length] : TINTS[pl.kind];
      const c = plain(hex);
      u.uTint.value[k].set(c.r, c.g, c.b);
      const pts = pl.outline.map((p) => new THREE.Vector3(...p));
      const line = this._chain([{ pts: [...pts, pts[0]] }], 2.4);
      return { kind: pl.kind, line };
    });

    const measures = room.measures.map((m) => {
      const a = new THREE.Vector3(...m.a), b = new THREE.Vector3(...m.b);
      const t = new THREE.Vector3(...m.tick).normalize().multiplyScalar(0.07);
      if (m.kind === "area") {
        // An area is a figure on its surface, no line.
        const label = this._label(m.label);
        label.position.copy(a);
        return { kind: m.kind, surface: m.surface, line: null, label };
      }
      const line = this._chain([
        { pts: [a, b], from: 0, to: 0.86 },
        { pts: [a.clone().sub(t), a.clone().add(t)], from: 0.86, to: 0.93 },
        { pts: [b.clone().sub(t), b.clone().add(t)], from: 0.93, to: 1 },
      ], 2.2);
      const label = this._label(m.label);
      // Beside the middle of the line, off to the tick side so it never sits on it.
      // Widths at the middle; heights low on their line, areas high on the wall: on a
      // narrow wall the three figures still stack instead of landing on each other.
      label.position.lerpVectors(a, b, m.kind === "height" ? 0.28 : 0.5).addScaledVector(t, 2.2);
      return { kind: m.kind, line, label };
    });

    const walls = room.plan.walls.map(([a, b]) =>
      this._chain([{ pts: [new THREE.Vector3(...a), new THREE.Vector3(...b)] }], 5.5));

    // The plan view: straight down over the floor, with "ahead" (where the photo looked)
    // at the top of the screen.
    const up = new THREE.Vector3(...room.up).normalize();
    const ahead = new THREE.Vector3(0, 0, -1).addScaledVector(up, up.z).normalize();
    const side = new THREE.Vector3().crossVectors(ahead, up);
    const flat = [...room.planes[0].outline, ...room.plan.walls.flat()].map((p) => new THREE.Vector3(...p));
    const along = (v, axis) => flat.map((p) => p.dot(axis));
    const span = (axis) => { const a = along(null, axis); return [Math.min(...a), Math.max(...a)]; };
    const [s0, s1] = span(side), [a0, a1] = span(ahead);
    const c0 = new THREE.Vector3(...room.planes[0].outline[0]);
    const lift = c0.dot(up);
    const centre = side.clone().multiplyScalar((s0 + s1) / 2).addScaledVector(ahead, (a0 + a1) / 2).addScaledVector(up, lift);

    // In the plan each wall's width moves onto its footprint, a little into the room.
    // (build_rooms.py writes width measures and plan walls in the same wall order.)
    const widths = measures.filter((M) => M.kind === "width");
    room.plan.walls.forEach(([a, b], i) => {
      if (!widths[i]) return;
      const mid = new THREE.Vector3(...a).add(new THREE.Vector3(...b)).multiplyScalar(0.5);
      const inward = centre.clone().sub(mid);
      inward.addScaledVector(up, -inward.dot(up));
      widths[i].home = widths[i].label.position.clone();
      widths[i].planAt = mid.addScaledVector(inward.normalize(), 0.3);
    });

    // Colour and material, one row per kind of surface: walls first (shown in full), then the
    // floor and ceiling. The scan runs along each surface: across a wall, away over a floor.
    const rows = [];
    for (const kind of ["wall", "floor", "ceiling"]) {
      const L = looks?.surfaces?.[kind];
      const ks = planes.map((P, k) => (P.kind === kind ? k : -1)).filter((k) => k >= 0);
      if (!L || !ks.length) continue;
      const c = plain(parseInt(L.hex.slice(1), 16));   // straight sRGB, as the shader wants
      let anchor = null, best = -1;
      for (const k of ks) {
        const pl = room.planes[k], n = new THREE.Vector3(...pl.n);
        const ax = kind === "wall" ? new THREE.Vector3().crossVectors(up, n) : ahead.clone().addScaledVector(n, -ahead.dot(n));
        ax.normalize();
        const along = pl.outline.map((p) => ax.dot(new THREE.Vector3(...p)));
        const lo = Math.min(...along), hi = Math.max(...along);
        u.uScanAx.value[k].set(ax.x, ax.y, ax.z, -lo);
        u.uScanLen.value[k] = Math.max(hi - lo, 0.1);
        u.uLook.value[k].set(c.r, c.g, c.b);
        // The leader starts from the middle of the biggest surface of the kind.
        if (hi - lo > best) {
          best = hi - lo;
          anchor = pl.outline.reduce((m, p) => m.add(new THREE.Vector3(...p)), new THREE.Vector3()).divideScalar(pl.outline.length);
        }
      }
      rows.push({ kind, planes: ks, anchor, row: this._lookRow(L), leader: this._leader() });
    }
    // The table reads top to bottom as the room does: ceiling, wall, floor.
    const order = ["ceiling", "wall", "floor"].filter((k) => rows.some((r) => r.kind === k));
    rows.forEach((r) => { r.slot = order.indexOf(r.kind) - (order.length - 1) / 2; });

    this.act = { planes, measures, walls, rows, up, ahead, centre, halfW: (s1 - s0) / 2, halfH: (a1 - a0) / 2 };
  }

  /**
   * One row of the colour table: a swatch, its hex (typed in), and the material with its
   * finish beneath, as on the slide. Redrawn only when what it shows changes.
   */
  _lookRow(L) {
    const px = 2 * Math.max(this.renderer.getPixelRatio(), 1);
    const mono = `600 ${16 * px}px ui-monospace, "SF Mono", Menlo, Consolas, "DejaVu Sans Mono", monospace`;
    const bold = `600 ${14 * px}px "Inter", "Helvetica Neue", system-ui, sans-serif`;
    const small = `400 ${12 * px}px "Inter", "Helvetica Neue", system-ui, sans-serif`;
    // The material as the slide names it: the category ("Painted plaster"), with Gemini's
    // own subtype only when it chose "other".
    const cat = L.category && L.category !== "other" ? L.category.replace(/_/g, " ") : L.material;
    L = { ...L, material: cat.charAt(0).toUpperCase() + cat.slice(1) };
    const c = document.createElement("canvas"), g = c.getContext("2d");
    const sw = 64 * px, sh = 44 * px, hexX = sw + 16 * px;
    g.font = mono;
    const matX = hexX + Math.ceil(g.measureText("#000000").width) + 18 * px;
    g.font = bold;
    let tw = g.measureText(L.material).width;
    g.font = small;
    tw = Math.max(tw, g.measureText(L.finish || "").width);
    c.width = Math.ceil(matX + tw + 4 * px); c.height = sh + 2 * px;
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({
      map: tex, transparent: true, depthTest: false, depthWrite: false, sizeAttenuation: false, opacity: 0,
    }));
    sp.center.set(0, 0.5);              // placed by its left edge, where the leader arrives
    sp.userData = { px: c.height / px, aspect: c.width / c.height };
    sp.renderOrder = 10;
    sp.visible = false;
    this.actGroup.add(sp);
    let last = "";
    const draw = (swatch, chars, mat) => {
      const key = `${swatch.toFixed(2)}|${chars}|${mat.toFixed(2)}`;
      if (key === last) return;
      last = key;
      g.clearRect(0, 0, c.width, c.height);
      const y = px;
      g.globalAlpha = swatch;
      g.beginPath();
      g.roundRect(px, y, sw - 2 * px, sh, 7 * px);
      g.fillStyle = L.hex; g.fill();
      g.lineWidth = px; g.strokeStyle = "rgba(28,28,26,0.55)"; g.stroke();
      g.globalAlpha = 1;
      g.textBaseline = "middle"; g.fillStyle = "#1C1C1A";
      g.font = mono;
      g.fillText(L.hex.slice(0, chars), hexX, y + sh / 2);
      g.globalAlpha = mat;
      g.font = bold;
      g.fillText(L.material, matX, y + sh / 2 - (L.finish ? 8 * px : 0));
      if (L.finish) {
        g.font = small; g.fillStyle = "#8C887F";
        g.fillText(L.finish, matX, y + sh / 2 + 10 * px);
      }
      g.globalAlpha = 1;
      tex.needsUpdate = true;
    };
    draw(0, 0, 0);
    return { sp, draw };
  }

  /** A thin ink line from a surface to its row: a chain of a fixed 360 discs (1.44 m at the
   *  chain's spacing), re-laid every frame by _layLeader as the camera moves its ends. */
  _leader() {
    return this._chain([{ pts: [new THREE.Vector3(), new THREE.Vector3(0, 0, -1.44)] }], 1.6);
  }

  /** Lay a leader's discs from a to b. */
  _layLeader(line, a, b) {
    const arr = line.geometry.attributes.position.array, N = arr.length / 3;
    for (let i = 0; i < N; i++) {
      const x = i / (N - 1);
      arr[i * 3] = a.x + (b.x - a.x) * x; arr[i * 3 + 1] = a.y + (b.y - a.y) * x; arr[i * 3 + 2] = a.z + (b.z - a.z) * x;
    }
    line.geometry.attributes.position.needsUpdate = true;
  }

  /** Dense disc chains along polylines; `from`/`to` place each part on the 0..1 reveal. */
  _chain(parts, size, color = COLOURS.ink) {
    const spacing = 0.004;
    const pos = [], along = [];
    for (const { pts, from = 0, to = 1 } of parts) {
      let total = 0;
      for (let i = 1; i < pts.length; i++) total += pts[i].distanceTo(pts[i - 1]);
      let run = 0;
      for (let i = 1; i < pts.length; i++) {
        const A = pts[i - 1], B = pts[i], L = A.distanceTo(B), n = Math.max(1, Math.ceil(L / spacing));
        for (let q = 0; q < n; q++) {
          const x = q / n;
          pos.push(A.x + (B.x - A.x) * x, A.y + (B.y - A.y) * x, A.z + (B.z - A.z) * x);
          along.push(from + (to - from) * ((run + L * x) / Math.max(total, 1e-6)));
        }
        run += L;
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(pos), 3));
    g.setAttribute("aAlong", new THREE.BufferAttribute(new Float32Array(along), 1));
    const p = new THREE.Points(g, new THREE.ShaderMaterial({
      uniforms: {
        uPx: { value: this.renderer.getPixelRatio() }, uSize: { value: size },
        uReveal: { value: 0 }, uOpacity: { value: 0 }, uColor: { value: plain(color) },
      },
      vertexShader: CHAIN_VERT, fragmentShader: CHAIN_FRAG,
      transparent: true, depthTest: false, depthWrite: false,
    }));
    p.frustumCulled = false;
    p.renderOrder = 8;
    p.visible = false;
    this.actGroup.add(p);
    return p;
  }

  /** A measurement: small ink figures on a paper tab, a constant size on screen. */
  _label(text) {
    const px = 2 * Math.max(this.renderer.getPixelRatio(), 1);
    const font = `500 ${13 * px}px "Inter", "Helvetica Neue", system-ui, sans-serif`;
    const c = document.createElement("canvas");
    const g = c.getContext("2d");
    g.font = font;
    const tw = Math.ceil(g.measureText(text).width), pad = 7 * px, h = 22 * px;
    c.width = tw + pad * 2; c.height = h;
    g.font = font;
    const r = h / 2;
    g.beginPath();
    g.roundRect(0.5 * px, 0.5 * px, c.width - px, h - px, r);
    g.fillStyle = "#F4F1EA"; g.fill();
    g.lineWidth = px; g.strokeStyle = "#DAD5C9"; g.stroke();
    g.fillStyle = "#1C1C1A"; g.textBaseline = "middle"; g.textAlign = "center";
    g.fillText(text, c.width / 2, h / 2 + 0.5 * px);
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({
      map: tex, transparent: true, depthTest: false, depthWrite: false, sizeAttenuation: false, opacity: 0,
    }));
    sp.userData = { px: h / px * 1, aspect: c.width / c.height };
    sp.renderOrder = 10;
    sp.visible = false;
    this.actGroup.add(sp);
    return sp;
  }

  /** Where the camera sits for the plan: high enough that floor and walls fit with margin. */
  _planPose() {
    const A = this.act, cam = this.camera;
    const tanV = Math.tan((cam.fov / 2) * DEG), tanH = tanV * cam.aspect;
    const H = 1.35 * Math.max(A.halfH / tanV, A.halfW / tanH, 1.5);
    const pos = A.centre.clone().addScaledVector(A.up, H);
    const m = new THREE.Matrix4().lookAt(pos, A.centre, A.ahead);
    return { pos, quat: new THREE.Quaternion().setFromRotationMatrix(m) };
  }

  /**
   * The hand sits half a metre from the lens, so turning the camera swings it much further
   * across the screen than the room. Find the largest turn (up to SWING degrees) that keeps
   * every hand point and the fingertip inside the 6% margins on this screen.
   */
  _fitSwing() {
    this.swing = SWING;
    if (!this.handPts || !this.cloud) return;
    const cam = this.camera, P = this.pivot, v = new THREE.Vector3();
    const fits = (deg) => {
      const r = -P.z + SWING_BACK * this.flatD, t = this.side * deg * DEG, p = SWING_PHI * DEG;
      cam.position.set(P.x + r * Math.cos(p) * Math.sin(t), P.y + r * Math.sin(p), P.z + r * Math.cos(p) * Math.cos(t));
      cam.lookAt(P);
      cam.updateMatrixWorld();
      return this.handPts.every((q) => {
        v.copy(q).project(cam);
        return v.z < 1 && Math.abs(v.x) <= 0.88 && Math.abs(v.y) <= 0.88;
      });
    };
    let deg = SWING;
    while (deg > 3 && !fits(deg)) deg -= 0.5;
    this.swing = deg;
  }

  /**
   * Packed as int16 positions, uint8 colour, uint8 object id. Returns the raw grid.
   * `shell`: the Gemini room shell's cloud. It flattens onto the same plane as the photo
   * (so the cleaned photo and the original line up), keeps out to 9 m (an empty room's far
   * wall is real), and gets its own uniforms.
   */
  _buildCloud(buffer, meta, f, shell = false) {
    const n = meta.count;
    const q = new Int16Array(buffer, 0, n * 3);
    const cols = new Uint8Array(buffer, n * 6, n * 3);
    const ids = new Uint8Array(buffer, n * 9, n);
    const [cx, cy, cz] = meta.centre, s = meta.scale;

    const grid = new Float32Array(n * 3);
    for (let i = 0; i < n * 3; i += 3) {
      grid[i] = cx + q[i] * s;
      grid[i + 1] = cy + q[i + 1] * s;
      grid[i + 2] = cz + q[i + 2] * s;
    }

    // Keep what lies inside the gate; past it the reconstruction is guesswork. Also drop
    // points on a sharp depth jump: monocular depth smears them into sheets between a near
    // object and the wall behind it, and they read as streaks once the camera turns.
    // The export keeps every stride-th pixel that has depth, so the grid can have holes:
    // find each point's cell by projecting it back through the camera.
    const st = meta.stride || 5, { cx: px, cy: py } = this.meta.intr;
    const gw = Math.ceil(this.meta.image.w / st) + 1, gh = Math.ceil(this.meta.image.h / st) + 1;
    const cell = new Int32Array(gw * gh).fill(-1);
    for (let i = 0; i < n; i++) {
      const z = Math.max(-grid[i * 3 + 2], 1e-6);
      const c = Math.round((px + (f * grid[i * 3]) / z) / st), r = Math.round((py - (f * grid[i * 3 + 1]) / z) / st);
      if (c >= 0 && c < gw && r >= 0 && r < gh) cell[r * gw + c] = i;
    }
    const zAt = (r, c) => {
      const i = r >= 0 && r < gh && c >= 0 && c < gw ? cell[r * gw + c] : -1;
      return i < 0 ? null : -grid[i * 3 + 2];
    };
    const keep = [];
    for (let r = 0; r < gh; r++) for (let c = 0; c < gw; c++) {
      const i = cell[r * gw + c];
      if (i < 0) continue;
      const z = -grid[i * 3 + 2];
      if (z > (shell ? 9 : GATE) || z < 0.05) continue;
      let jump = 0;
      for (const [dr, dc] of [[0, -1], [0, 1], [-1, 0], [1, 0]]) {
        const zz = zAt(r + dr, c + dc);
        if (zz !== null) jump = Math.max(jump, Math.abs(zz - z));
      }
      if (jump > 0.045 * z) continue;
      keep.push(i);
    }
    const m = keep.length;
    const pos = new Float32Array(m * 3), col = new Float32Array(m * 3), rnd = new Float32Array(m);
    const obj = new Float32Array(m);
    const zs = new Float32Array(m);
    keep.forEach((i, j) => {
      for (let k = 0; k < 3; k++) {
        pos[j * 3 + k] = grid[i * 3 + k];
        col[j * 3 + k] = cols[i * 3 + k] / 255;   // straight sRGB; the shader skips conversion
      }
      // A fixed per-point stagger (hash of the index), so replays crack open identically.
      const x = Math.sin(i * 12.9898) * 43758.5453;
      rnd[j] = x - Math.floor(x);
      obj[j] = ids[i];
      zs[j] = -grid[i * 3 + 2];
    });

    // The camera turns around the room's middle distance, and the photo flattens onto it.
    if (!shell) {
      const sorted = Array.from(zs).sort((a, b) => a - b);
      this.flatD = clamp(sorted[Math.floor(m * 0.5)] || 2.5, 0.8, 4.5);
      this.pivot.set(0, 0, -this.flatD);
    }

    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("aCol", new THREE.BufferAttribute(col, 3));
    g.setAttribute("aRand", new THREE.BufferAttribute(rnd, 1));
    g.setAttribute("aObj", new THREE.BufferAttribute(obj, 1));
    g.setAttribute("aPlane", new THREE.BufferAttribute(new Float32Array(m).fill(255), 1));

    const uniforms = {
      uSize: { value: 1.3 },
      uHalfH: { value: this.renderer.domElement.height / 2 },
      uSpacing: { value: (meta.stride || 5) / f },
      uDepth: { value: 0 },
      uFlatD: { value: this.flatD },
      uCand: { value: 0 },
      uPickId: { value: -1 },
      uPick: { value: 0 },
      uPaper: { value: plain(COLOURS.paper) },
      uLeaf: { value: plain(COLOURS.leaf) },
      uInk: { value: plain(COLOURS.ink) },
      uOpacity: { value: 0 },
      uPl: { value: Array.from({ length: 8 }, () => new THREE.Vector4()) },
      uTint: { value: Array.from({ length: 8 }, () => new THREE.Vector3()) },
      uSnap: { value: new Array(8).fill(0) },
      uFlick: { value: new Array(8).fill(0) },
      uHide: { value: new Array(8).fill(0) },
      uTick: { value: 0 },
      uEmpty: { value: 0 },
      uFlickFurn: { value: 0 },
      uDissolve: { value: 0 },
      uFlickRest: { value: 0 },
      uFaint: { value: 0 },
      uPlan: { value: 0 },
      uFloor: { value: new THREE.Vector4() },
      uScanAx: { value: Array.from({ length: 8 }, () => new THREE.Vector4()) },
      uScan: { value: new Array(8).fill(0) },
      uScanLen: { value: new Array(8).fill(1) },
      uDim: { value: new Array(8).fill(0) },
      uLook: { value: Array.from({ length: 8 }, () => new THREE.Vector3()) },
      uAmber: { value: plain(COLOURS.amber) },
      uRecol: { value: 0 },
    };
    const points = new THREE.Points(g, new THREE.ShaderMaterial({
      uniforms, vertexShader: POINT_VERT, fragmentShader: POINT_FRAG, transparent: true,
    }));
    points.frustumCulled = false;
    points.visible = false;
    this.scene.add(points);
    if (shell) {
      this.shell = points; this.shellU = uniforms; this.shellKeep = keep;
    } else {
      this.cloud = points; this.uniforms = uniforms; this.keep = keep;
    }
    return { grid, cell, gw, gh };
  }

  /** The 21 hand points, lifted to 3D through the cloud's own depth at those pixels. */
  _buildHand(meta, raw) {
    const { f, cx, cy } = meta.intr;
    const stride = meta.cloud.stride || 5;

    // The hand is the nearest thing in its neighbourhood, and fingers are thin enough that a
    // plain median lands on the wall behind them. So: a near quantile of a 7×7 window, then
    // every joint held within a band around the palm's depth.
    const nearAt = (u, v) => {
      if (!raw) return this.flatD || 1;
      const c0 = Math.round(u / stride), r0 = Math.round(v / stride), zs = [];
      for (let dr = -3; dr <= 3; dr++) for (let dc = -3; dc <= 3; dc++) {
        const r = clamp(r0 + dr, 0, raw.gh - 1), c = clamp(c0 + dc, 0, raw.gw - 1);
        const i = raw.cell[r * raw.gw + c];
        const z = i < 0 ? 0 : -raw.grid[i * 3 + 2];
        if (z > 0.05) zs.push(z);
      }
      zs.sort((a, b) => a - b);
      return zs.length ? zs[Math.floor(zs.length * 0.15)] : this.flatD || 1;
    };
    const near = meta.hand.kps.map(([u, v]) => nearAt(u, v));
    const palm = [...near].sort((a, b) => a - b)[near.length >> 1];
    const depthAt = (u, v) => clamp(nearAt(u, v), palm * 0.8, palm * 1.25);
    const lift = ([u, v]) => {
      const z = depthAt(u, v);
      return new THREE.Vector3(((u - cx) * z) / f, (-(v - cy) * z) / f, -z);
    };

    this.handPts = meta.hand.kps.map(lift);
    const tip = lift(meta.hand.tip);
    this.handPts.push(tip);
    this.tipDepth = -tip.z;

    const pos = new Float32Array(this.handPts.length * 3);
    const size = new Float32Array(this.handPts.length).fill(9);
    size[size.length - 1] = 14;       // the fingertip, 1.5×
    // Reveal order: the wrist, then each joint by how far along its finger it sits.
    const order = new Float32Array(this.handPts.length);
    for (const f of FINGERS) f.forEach((kp, j) => { order[kp] = j * 5 + FINGERS.indexOf(f); });
    order[order.length - 1] = 24;
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("aSize", new THREE.BufferAttribute(size, 1));
    g.setAttribute("aK", new THREE.BufferAttribute(order, 1));
    this.dots = new THREE.Points(g, new THREE.ShaderMaterial({
      uniforms: {
        uPx: { value: this.renderer.getPixelRatio() },
        uAmber: { value: plain(COLOURS.amber) },
        uPaper: { value: plain(COLOURS.paper) },
        uOpacity: { value: 0 },
        uProg: { value: 0 },
      },
      vertexShader: DOT_VERT, fragmentShader: DOT_FRAG,
      transparent: true, depthTest: false, depthWrite: false,
    }));
    this.dots.frustumCulled = false;
    this.dots.renderOrder = 7;
    this.group.add(this.dots);

    // Finger lines, sampled densely between each pair of joints.
    const nb = FINGERS.length * 4 * PER_BONE;
    const bg = new THREE.BufferGeometry();
    const along = new Float32Array(nb);
    let j = 0;
    for (const f of FINGERS) for (let b = 0; b < 4; b++) for (let q = 0; q < PER_BONE; q++) {
      along[j++] = (b + q / (PER_BONE - 1)) / 4;
    }
    bg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(nb * 3), 3));
    bg.setAttribute("aAlong", new THREE.BufferAttribute(along, 1));
    this.bones = new THREE.Points(bg, new THREE.ShaderMaterial({
      uniforms: {
        uPx: { value: this.renderer.getPixelRatio() },
        uReveal: { value: 0 }, uOpacity: { value: 0 },
        uInk: { value: plain(COLOURS.ink) },
      },
      vertexShader: BONE_VERT, fragmentShader: BONE_FRAG,
      transparent: true, depthTest: false, depthWrite: false,
    }));
    this.bones.frustumCulled = false;
    this.bones.renderOrder = 6;
    this.group.add(this.bones);

    // The amber ring around the pointing fingertip.
    const rg = new THREE.BufferGeometry();
    rg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3), 3));
    rg.setAttribute("aSize", new THREE.BufferAttribute(new Float32Array([34]), 1));
    rg.setAttribute("aK", new THREE.BufferAttribute(new Float32Array([0]), 1));
    this.tipRing = new THREE.Points(rg, new THREE.ShaderMaterial({
      uniforms: {
        uPx: { value: this.renderer.getPixelRatio() }, uProg: { value: 1 },
        uAmber: { value: plain(COLOURS.amber) }, uOpacity: { value: 0 }, uGrow: { value: 0 },
      },
      vertexShader: DOT_VERT, fragmentShader: RING_FRAG,
      transparent: true, depthTest: false, depthWrite: false,
    }));
    this.tipRing.frustumCulled = false;
    this.tipRing.renderOrder = 8;
    this.group.add(this.tipRing);
  }

  /** Axis-aligned boxes only, swept left to right. Ink hairlines; the chosen one turns leaf. */
  _buildBoxes(objects, pickIndex) {
    const usable = objects.filter((o) => {
      const a = o.aabb;
      return a && [0, 1, 2].every((k) => a.max[k] - a.min[k] > 1e-4);
    });
    usable.sort((a, b) => a.centroid[0] - b.centroid[0]);

    usable.forEach((o, k) => {
      const a = o.aabb;
      const size = [0, 1, 2].map((i) => a.max[i] - a.min[i]);
      const centre = [0, 1, 2].map((i) => (a.min[i] + a.max[i]) / 2);
      const isPick = o.i === pickIndex;
      const edges = boxEdges(size);
      // WebGL lines are one pixel wide; the chosen box is drawn three times at slightly
      // different scales to read as a heavier line.
      const lines = (isPick ? [1, 1.005, 0.995] : [1]).map((sc) => {
        const l = new THREE.LineSegments(edges, new THREE.ShaderMaterial({
          uniforms: { uColor: { value: plain(COLOURS.ink) }, uOpacity: { value: 0 }, uReveal: { value: 0 } },
          vertexShader: EDGE_VERT, fragmentShader: EDGE_FRAG,
          transparent: true, depthWrite: false,
        }));
        l.position.set(...centre);
        l.scale.setScalar(sc);
        l.renderOrder = isPick ? 4 : 3;
        this.group.add(l);
        return l;
      });
      let fill = null;
      if (isPick) {
        fill = new THREE.Mesh(new THREE.BoxGeometry(...size), new THREE.MeshBasicMaterial({
          color: COLOURS.leaf, transparent: true, opacity: 0, depthWrite: false,
        }));
        fill.position.set(...centre);
        fill.renderOrder = 2;
        this.group.add(fill);
      }
      this.boxes.push({ lines, fill, isPick, order: usable.length > 1 ? k / (usable.length - 1) : 0 });
    });
  }

  /**
   * The line of sight through the fingertip, to the chosen box. It starts a hand's width
   * behind the fingertip rather than at the eye: from the turned camera the eye end sits
   * right beside the lens and would swell into a wedge across the screen.
   */
  _buildRay(dir, pickObj) {
    const hit = (pickObj && rayBoxDistance(dir, pickObj.aabb)) ?? 4.0;
    const start = clamp(this.tipDepth / Math.max(-dir.z, 0.05) - 0.12, 0, hit * 0.8);
    const len = hit - start;
    const make = (radius, base) => {
      const geo = new THREE.CylinderGeometry(radius, radius, 1, 16, 1, true);
      geo.translate(0, 0.5, 0);           // base at the origin; scaling grows it forwards
      const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
        color: COLOURS.amber, transparent: true, opacity: 0, depthTest: false, depthWrite: false,
      }));
      m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
      m.position.copy(dir).multiplyScalar(start);
      m.userData.base = base;
      this.group.add(m);
      return m;
    };
    const halo = make(0.04, 0.22);        // the soft orange glow around the line
    const core = make(0.011, 1.0);
    halo.renderOrder = 5; core.renderOrder = 5.5;
    const end = new THREE.Mesh(
      new THREE.SphereGeometry(0.03, 20, 14),
      new THREE.MeshBasicMaterial({ color: COLOURS.amber, transparent: true, opacity: 0, depthTest: false, depthWrite: false }),
    );
    end.position.copy(dir).multiplyScalar(hit);
    end.renderOrder = 5.5;
    this.group.add(end);
    this.ray = { core, halo, end, len };
  }

  clear() {
    for (const o of [this.shellPhoto, this.shell, this.photo, this.cloud, this.spot]) {
      if (!o) continue;
      this.scene.remove(o);
      if (o !== this.shellPhoto) o.geometry.dispose();   // the shell photo shares the photo's plane
      o.material.dispose();
    }
    this.shellPhoto = this.shell = this.shellU = this.shellKeep = null;
    for (const grp of [this.group, this.actGroup]) {
      while (grp.children.length) {
        const c = grp.children.pop();
        c.geometry?.dispose();
        c.material?.map?.dispose();
        c.material?.dispose();
      }
    }
    this.act = null;
    this.photo = this.cloud = this.spot = this.dots = this.bones = this.tipRing = this.ray = this.uniforms = null;
    this.boxes = [];
  }

  // ── per frame ────────────────────────────────────────────────────────────

  /**
   * s = {
   *   photo, cloud      0..1 opacities (they cross-fade)
   *   depth             0..1 flat photo plane → real depth
   *   theta, phi        camera turn around the room's middle, degrees
   *   back              camera pulled back from where the photo was taken, metres
   *   dim               0..1 the photo dims to ink away from the fingertip
   *   dots              0..1 hand dots arrive, wrist to fingertip;  hand 0..1 hand visibility
   *   bones             0..1 finger lines draw out from the wrist
   *   tip               0..1 the ring around the fingertip
   *   cand              0..1 the room behind the candidates recedes into the paper
   *   boxes             0..1 the box sweep, left to right, each box drawing its own edges
   *   ray               0..1 ray growth;   rayFade 0..1
   *   leaf              0..1 chosen box turns leaf;   others 0..1 the rest fade away
   *   overlay           0..1 multiplies everything drawn on the photo
   * }
   */
  update(s) {
    if (!this.photo) return;
    const hasCloud = !!this.cloud;
    this.photo.material.opacity = hasCloud ? s.photo : 1;
    this.photo.visible = this.photo.material.opacity > 0.003;
    this.spot.material.uniforms.uOpacity.value = s.dim * this.photo.material.opacity;
    this.spot.visible = s.dim > 0.003;

    if (hasCloud) {
      const u = this.uniforms;
      u.uOpacity.value = s.cloud;
      u.uDepth.value = s.depth;
      u.uCand.value = s.cand;
      u.uPick.value = s.leaf;
      this.cloud.visible = s.cloud > 0.003;
    }

    // Camera: turn around the room's middle. At zero it is exactly where the photo was taken.
    const P = this.pivot, r = -P.z + (s.back || 0);
    const t = s.theta * DEG, p = s.phi * DEG;
    this.camera.position.set(P.x + r * Math.cos(p) * Math.sin(t), P.y + r * Math.sin(p), P.z + r * Math.cos(p) * Math.cos(t));
    this.camera.lookAt(P);

    const act = s.act;
    if (this.act && act && act.plan > 0) {
      // Rise to the plan: the same camera, slerped to straight down over the floor.
      const pose = this._planPose(), k = act.plan;
      this.camera.position.lerp(pose.pos, k);
      this.camera.quaternion.slerp(pose.quat, k);
    }
    this._updateAct(act, s.overlay);

    // The hand rides along with the flattening, exactly like the points under it.
    if (this.dots) {
      const k = hasCloud ? 1 - Math.pow(2, -10 * clamp(s.depth)) : 0;
      const now = this.handPts.map((q) => q.clone().multiplyScalar((this.flatD || -q.z) / -q.z).lerp(q, k));
      const arr = this.dots.geometry.attributes.position.array;
      now.forEach((q, i) => { arr[i * 3] = q.x; arr[i * 3 + 1] = q.y; arr[i * 3 + 2] = q.z; });
      this.dots.geometry.attributes.position.needsUpdate = true;
      const hand = s.hand * s.overlay;
      this.dots.material.uniforms.uProg.value = s.dots;
      this.dots.material.uniforms.uOpacity.value = hand;
      this.dots.visible = s.dots > 0.003 && hand > 0.003;

      const b = this.bones.geometry.attributes.position.array;
      let j = 0;
      for (const f of FINGERS) for (let e = 0; e < 4; e++) {
        const A = now[f[e]], B = now[f[e + 1]];
        for (let q = 0; q < PER_BONE; q++) {
          const x = q / (PER_BONE - 1);
          b[j++] = A.x + (B.x - A.x) * x; b[j++] = A.y + (B.y - A.y) * x; b[j++] = A.z + (B.z - A.z) * x;
        }
      }
      this.bones.geometry.attributes.position.needsUpdate = true;
      this.bones.material.uniforms.uReveal.value = s.bones;
      this.bones.material.uniforms.uOpacity.value = hand;
      this.bones.visible = s.bones > 0.003 && hand > 0.003;

      const tip = now[now.length - 1];
      this.tipRing.geometry.attributes.position.array.set([tip.x, tip.y, tip.z]);
      this.tipRing.geometry.attributes.position.needsUpdate = true;
      this.tipRing.material.uniforms.uGrow.value = s.tip;
      this.tipRing.material.uniforms.uOpacity.value = s.tip * hand;
      this.tipRing.visible = s.tip * hand > 0.003;
    }

    const leaf = plain(COLOURS.leaf), ink = plain(COLOURS.ink);
    for (const b of this.boxes) {
      // Each box gets its own window inside the sweep, and draws its edges within it.
      const x = clamp((s.boxes - b.order * 0.6) / 0.4);
      const appear = x > 0 ? 1 : 0;
      let op, col;
      if (b.isPick) {
        op = appear * (0.55 + 0.45 * s.leaf);
        col = ink.clone().lerp(leaf, s.leaf);
      } else {
        op = appear * 0.55 * (1 - s.others);
        col = ink;
      }
      op *= s.overlay * (s.boxFade ?? 1);
      for (const l of b.lines) {
        const u = l.material.uniforms;
        u.uOpacity.value = op;
        u.uColor.value.copy(col);
        u.uReveal.value = ease(x);
        l.visible = op > 0.002;
      }
      if (b.fill) {
        b.fill.material.opacity = 0.12 * s.leaf * appear * s.overlay * (s.boxFade ?? 1);
        b.fill.visible = b.fill.material.opacity > 0.002;
      }
    }

    if (this.ray) {
      const { core, halo, end, len } = this.ray;
      const grow = Math.max(len * s.ray, 0.0001);
      for (const m of [core, halo]) {
        m.scale.set(1, grow, 1);
        m.material.opacity = m.userData.base * s.rayFade * s.overlay;
        m.visible = s.ray > 0.002 && s.rayFade * s.overlay > 0.002;
      }
      end.material.opacity = s.rayFade * s.overlay * clamp((s.ray - 0.96) / 0.04);
      end.visible = end.material.opacity > 0.002;
    }
  }

  /**
   * a = {
   *   live        0..1 the act is on (multiplies everything it draws)
   *   empty       0..1 furniture leaves
   *   tick        seconds, drives the RANSAC flicker
   *   flick[k]    0..1 surface k is being tested;   snap[k] 0..1 surface k snaps flat
   *   trace[k]    0..1 surface k's outline draws in
   *   meas[m]     0..1 measuring line m draws in;   label[m] 0..1 its figure
   *   plan        0..1 the camera rises to the plan;   walls 0..1 the plan's wall lines
   * }
   */
  _updateAct(a, overlay) {
    if (!this.uniforms) return;
    const on = this.act && a ? a.live * overlay : 0;
    // The original room emptying: the furniture, then everything else, flickering out.
    const o = this.uniforms;
    o.uEmpty.value = on ? a.empty : 0;
    o.uFlickFurn.value = on ? a.flickFurn : 0;
    o.uDissolve.value = on ? a.dissolve : 0;
    o.uFlickRest.value = on ? a.flickRest : 0;
    o.uTick.value = on ? a.tick : 0;
    if (!this.shellU) return;

    // The shell: its photo, then its cloud, which RANSAC works on.
    const sh = on ? a.shellPhoto * overlay : 0, sc = on ? a.shellCloud * overlay : 0;
    this.shellPhoto.material.opacity = sh;
    this.shellPhoto.visible = sh > 0.003;
    const u = this.shellU;
    u.uOpacity.value = sc;
    u.uDepth.value = on ? a.shellDepth : 0;
    this.shell.visible = sc > 0.003;
    u.uFaint.value = on ? a.leftovers : 0;
    u.uPlan.value = on ? a.plan : 0;
    u.uTick.value = on ? a.tick : 0;
    for (let k = 0; k < 8; k++) {
      const P = this.act?.planes[k];
      u.uSnap.value[k] = on && P ? a.snap[k] * a.shellDepth : 0;
      u.uFlick.value[k] = on && P ? a.flick[k] : 0;
      u.uHide.value[k] = on && P && P.kind === "ceiling" ? a.plan : 0;
      // Colour and material: the surface Gemini is reading stays lit, the others dim.
      const R = P && this.act.rows.find((r) => r.planes.includes(k));
      let dim = 0;
      this.act?.rows.forEach((r, i) => { if (r !== R) dim = Math.max(dim, a?.looks?.[i]?.focus ?? 0); });
      u.uDim.value[k] = on && P ? dim : 0;
      u.uScan.value[k] = on && R ? a.looks[this.act.rows.indexOf(R)].scan : 0;
    }
    u.uRecol.value = on ? (a.recolour ?? 0) * (a.draw ?? 1) : 0;
    if (!this.act) return;
    // Everything drawn (outlines, lines, figures) leaves before the shell folds back up.
    const ink = on * (a?.draw ?? 1);
    const show = (obj, reveal, op) => {
      if (!obj) return;
      obj.material.uniforms.uReveal.value = reveal;
      obj.material.uniforms.uOpacity.value = op;
      obj.visible = reveal > 0.001 && op > 0.003;
    };
    const plan = a?.plan ?? 0;
    this.act.planes.forEach((P, k) => {
      // In the plan only the floor's outline stays; walls are drawn as their footprints.
      const keep = P.kind === "floor" ? 1 : 1 - plan;
      show(P.line, on ? a.trace[k] : 0, 0.8 * ink * keep);
    });
    const cam = this.camera, H = this.renderer.domElement.clientHeight || this.renderer.domElement.height;
    const P11 = 1 / Math.tan((cam.fov / 2) * DEG);
    // While Gemini reads the surfaces, the measurements step back.
    const back = 1 - 0.8 * (a?.lookDim ?? 0);
    this.act.measures.forEach((M, m) => {
      // In the plan the lines step aside: heights have no length from above, and widths
      // move their figures onto the wall footprints.
      show(M.line, on ? a.meas[m] : 0, 0.9 * ink * (1 - plan) * back);
      // Figures that stay in the plan: wall widths (moved onto the footprints) and the floor.
      const keep = M.planAt || M.surface === "floor" ? 1 : 1 - plan;
      if (M.planAt) M.label.position.lerpVectors(M.home, M.planAt, plan);
      const sp = M.label, op = on ? ink * a.label[m] * keep * (plan > 0 ? 1 : back) : 0;
      sp.material.opacity = op;
      sp.visible = op > 0.003;
      const h = (2 * sp.userData.px) / (P11 * H);
      sp.scale.set(h * sp.userData.aspect, h, 1);
    });
    for (const W of this.act.walls) show(W, on ? a.walls : 0, 0.9 * ink * (a?.plan ?? 0));
    this._updateRows(a, on ? ink * (a?.table ?? 0) : 0, P11, H);
  }

  /**
   * The colour table, to the right of the photo's frame (or as far right as fits): rows
   * held in place on screen, each tied to its surface by a leader.
   */
  _updateRows(a, op, P11, H) {
    const rows = this.act.rows;
    if (!rows.length) return;
    const cam = this.camera, el = this.renderer.domElement;
    const W = el.clientWidth || el.width, Hc = el.clientHeight || el.height;
    cam.updateMatrixWorld();
    const { w, h } = this.meta.image;
    const photoHalf = (this.frameFrac * Hc * (w / h)) / W;
    const at = (x, y) => {
      const v = new THREE.Vector3(x, y, 0.5).unproject(cam).sub(cam.position).normalize();
      return cam.position.clone().addScaledVector(v, 2);
    };
    rows.forEach((r, i) => {
      const L = a?.looks?.[i], sp = r.row.sp;
      const o = L ? op : 0;
      const hgt = (2 * sp.userData.px) / (P11 * H);
      sp.scale.set(hgt * sp.userData.aspect, hgt, 1);
      const wide = (2 * sp.userData.px * sp.userData.aspect) / W;
      const x = Math.min(photoHalf + 0.1, 1 - wide - 0.04), y = (-r.slot * 2 * 66) / Hc;
      sp.position.copy(at(x, y));
      r.row.draw(L ? L.swatch : 0, L ? Math.round(L.hex * 7) : 0, L ? L.material : 0);
      sp.material.opacity = o;
      sp.visible = o > 0.003 && L.swatch > 0.003;
      this._layLeader(r.leader, r.anchor, at(x - 12 / W, y));
      const lu = r.leader.material.uniforms;
      lu.uReveal.value = L ? L.leader : 0;
      lu.uOpacity.value = 0.55 * o;
      r.leader.visible = o > 0.003 && lu.uReveal.value > 0.001;
    });
  }
}

/** Where a ray from the origin first meets an axis-aligned box. */
function rayBoxDistance(d, a) {
  let tmin = -Infinity, tmax = Infinity;
  const D = [d.x, d.y, d.z];
  for (let k = 0; k < 3; k++) {
    if (Math.abs(D[k]) < 1e-9) {
      if (0 < a.min[k] || 0 > a.max[k]) return null;
    } else {
      const t1 = a.min[k] / D[k], t2 = a.max[k] / D[k];
      tmin = Math.max(tmin, Math.min(t1, t2));
      tmax = Math.min(tmax, Math.max(t1, t2));
    }
  }
  if (tmax < tmin || tmax < 0) return null;
  return Math.max(tmin, 0);
}

/**
 * The twelve edges of a box centred on the origin, ordered to draw like a hand would:
 * the floor outline, the four uprights, then the top. Each vertex carries its edge index
 * (and +1 at the far end), so the shader can reveal the outline continuously.
 */
function boxEdges([sx, sy, sz]) {
  const x = sx / 2, y = sy / 2, z = sz / 2;
  const c = (i, j, k) => [i ? x : -x, j ? y : -y, k ? z : -z];
  const loop = (j) => [[c(0, j, 0), c(1, j, 0)], [c(1, j, 0), c(1, j, 1)], [c(1, j, 1), c(0, j, 1)], [c(0, j, 1), c(0, j, 0)]];
  const ups = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([i, k]) => [c(i, 0, k), c(i, 1, k)]);
  const list = [...loop(0), ...ups, ...loop(1)];
  const pos = new Float32Array(24 * 3), e = new Float32Array(24);
  list.forEach(([a, b], n) => {
    pos.set(a, n * 6); pos.set(b, n * 6 + 3);
    e[n * 2] = n; e[n * 2 + 1] = n + 1;
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("aE", new THREE.BufferAttribute(e, 1));
  return g;
}
