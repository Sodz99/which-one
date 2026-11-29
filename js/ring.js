/**
 * The ring: every recording as a small photo card on a slowly turning display stand.
 *
 * Cards face outward and carry the photo on both faces, so cards on the far side read the
 * right way round. Depth fade, hover lift, the open/close glide and the fade of the other
 * cards are all plain numbers that main.js glides; this file only turns them into geometry.
 */

import * as THREE from "../vendor/three.module.js";
import { COLOURS } from "./room.js";
import { clamp, lerp } from "./ease.js";

const DEG = Math.PI / 180;
const CARD_H = 1, CARD_W = 0.75;

export class Ring {
  constructor(renderer, ids, thumbs) {
    this.renderer = renderer;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(30, 1, 0.1, 200);
    this.ids = ids;
    this.rot = 0;
    this.cards = ids.map((id, i) => this._card(thumbs[i], i));
    this.raycaster = new THREE.Raycaster();
  }

  _card(tex, i) {
    const g = new THREE.Group();
    const plane = new THREE.PlaneGeometry(CARD_W, CARD_H);
    const mat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: true });
    const front = new THREE.Mesh(plane, mat);
    const back = new THREE.Mesh(plane, mat);
    back.rotation.y = Math.PI;              // same photo, readable from behind
    const edge = new THREE.LineLoop(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(-CARD_W / 2, -CARD_H / 2, 0.001), new THREE.Vector3(CARD_W / 2, -CARD_H / 2, 0.001),
        new THREE.Vector3(CARD_W / 2, CARD_H / 2, 0.001), new THREE.Vector3(-CARD_W / 2, CARD_H / 2, 0.001),
      ]),
      new THREE.LineBasicMaterial({ color: COLOURS.hairline, transparent: true }),
    );
    g.add(front, back, edge);
    front.userData.card = back.userData.card = i;
    this.scene.add(g);

    // A soft warm shade on the floor under the card.
    const shadow = new THREE.Mesh(
      new THREE.PlaneGeometry(CARD_W * 1.5, CARD_W * 0.55),
      new THREE.MeshBasicMaterial({ map: shadeTexture(), color: COLOURS.ink, transparent: true, depthWrite: false }),
    );
    shadow.rotation.x = -Math.PI / 2;
    shadow.renderOrder = -1;
    this.scene.add(shadow);

    return {
      i, group: g, front, back, edge, mat, shadow, slot: new THREE.Vector3(),
      hover: 0, appear: 0, // set by main.js
    };
  }

  // ── layout ───────────────────────────────────────────────────────────────

  resize(w, h) {
    const cam = this.camera;
    cam.aspect = w / h;
    cam.updateProjectionMatrix();
    const tanV = Math.tan((cam.fov / 2) * DEG), tanH = tanV * cam.aspect;
    const n = this.cards.length;

    // The front card is ~12% of the screen height; the ring spans ~70% of the width.
    let front = CARD_H / (0.24 * tanV);
    const want = 0.7;
    let R = (2 * want * tanH * front) / Math.max(2 - 2 * want * tanH, 0.2);
    // Never so tight that the cards overlap…
    R = Math.max(R, (n * CARD_W * 1.25) / (2 * Math.PI));
    // …and on narrow screens step back until the ring fits.
    front = Math.max(front, R / (0.92 * tanH) - R);
    this.R = R;
    this.dist = front + R;
    const el = 8 * DEG;
    cam.position.set(0, this.dist * Math.sin(el), this.dist * Math.cos(el));
    cam.lookAt(0, -0.05, 0);
    cam.updateMatrixWorld();
  }

  /** Where the opened card sits: square to the camera, filling `frac` of the height. */
  frameTransform(frac) {
    const cam = this.camera, d = 3;
    const dir = new THREE.Vector3();
    cam.getWorldDirection(dir);
    const pos = cam.position.clone().addScaledVector(dir, d);
    const scale = (frac * 2 * d * Math.tan((cam.fov / 2) * DEG)) / CARD_H;
    return { pos, quat: cam.quaternion.clone(), scale };
  }

  /** The ring angle that brings card i to the front. */
  frontAngle(i) {
    return -(i * 2 * Math.PI) / this.cards.length;
  }

  // ── per frame ────────────────────────────────────────────────────────────

  /**
   * s = {
   *   open:   index of the lifted card, or -1
   *   lift:   0..1 that card's glide from its slot to the frame
   *   others: 0..1 how present the other cards are
   *   frac:   frame height fraction
   * }
   */
  update(s) {
    const n = this.cards.length, R = this.R;
    const camPos = this.camera.position;
    const frame = s.open >= 0 ? this.frameTransform(s.frac) : null;
    const q = new THREE.Quaternion(), yAxis = new THREE.Vector3(0, 1, 0);

    // How much any card is hovered: everyone else softens back.
    const anyHover = Math.max(0, ...this.cards.map((c) => c.hover));

    for (const c of this.cards) {
      const a = this.rot + (c.i * 2 * Math.PI) / n;
      const rise = (1 - c.appear) * -0.15;
      const slot = c.slot.set(R * Math.sin(a), rise, R * Math.cos(a));
      q.setFromAxisAngle(yAxis, a);

      // Hover: grow to 1.4× and come ~15% closer.
      const toCam = camPos.clone().sub(slot);
      const pos = slot.clone().addScaledVector(toCam, 0.15 * c.hover);
      let scale = 1 + 0.4 * c.hover;
      let quat = q.clone();

      // Depth fade: back of the ring towards the paper.
      const back = clamp((R - R * Math.cos(a)) / (2 * R));
      let op = (1 - 0.65 * back) * c.appear;
      op *= 1 - 0.4 * clamp(anyHover - c.hover);

      if (c.i === s.open && frame) {
        const k = s.lift;
        pos.lerp(frame.pos, k);
        quat.slerp(frame.quat, k);
        scale = lerp(scale, frame.scale, k);
        op = lerp(op, 1, k);
      } else if (s.open >= 0 || s.others < 1) {
        // The rest drift outward and fade into the paper.
        const away = 1 - s.others;
        pos.multiplyScalar(1 + 0.35 * away);
        op *= s.others;
      }

      c.group.position.copy(pos);
      c.group.quaternion.copy(quat);
      c.group.scale.setScalar(scale);
      c.mat.opacity = op;
      c.edge.material.opacity = op * (c.i === s.open ? 1 - s.lift : 1);
      c.group.visible = op > 0.003;
      // Lifted and hovered cards draw over the ring.
      c.group.renderOrder = c.i === s.open ? 10 : c.hover > 0.01 ? 5 : 0;
      for (const m of [c.front, c.back]) m.renderOrder = c.group.renderOrder;

      // Shadow: on the floor under the card; wider and lighter as the card lifts.
      const sh = c.shadow;
      sh.position.set(slot.x, -CARD_H / 2 - 0.08, slot.z);
      sh.scale.set(1 + 0.5 * c.hover, 1, 1 + 0.5 * c.hover);
      sh.material.opacity = 0.07 * op * (1 - 0.4 * c.hover) * (c.i === s.open ? 1 - s.lift : 1);
      sh.visible = sh.material.opacity > 0.002;
    }
  }

  /** Index of the card under a normalised device coordinate, or -1. */
  pick(ndc) {
    this.raycaster.setFromCamera(ndc, this.camera);
    const meshes = this.cards.filter((c) => c.group.visible && c.mat.opacity > 0.2).flatMap((c) => [c.front, c.back]);
    const hit = this.raycaster.intersectObjects(meshes, false)[0];
    return hit ? hit.object.userData.card : -1;
  }
}

let _shade = null;
function shadeTexture() {
  if (_shade) return _shade;
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d");
  const grd = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  grd.addColorStop(0, "rgba(255,255,255,1)");
  grd.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grd;
  g.fillRect(0, 0, 128, 128);
  _shade = new THREE.CanvasTexture(c);
  return _shade;
}
