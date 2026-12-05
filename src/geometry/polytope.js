// Exact volume integration for *linear* regions (idea.md §2, "Volume
// computation"): the root box intersected with affine half-spaces is a
// convex polytope, whose volume is computed exactly by vertex enumeration
// and a cone decomposition from an interior point.
//
// Only linear rules are supported. Any non-affine field raises
// NotPolytopeError, so callers can fall back to box subdivision.
// slabOut (a union of two half-spaces) is expanded into disjoint pieces.

import { AffineField } from './predicates/affine.js';
import { boxVolume } from './box.js';
import { constraint } from './region.js';

export class NotPolytopeError extends Error {
  constructor(msg) {
    super(msg);
    this.name = 'NotPolytopeError';
  }
}

const MAX_PIECES = 256;

const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
const cross = (u, v) => [
  u[1] * v[2] - u[2] * v[1],
  u[2] * v[0] - u[0] * v[2],
  u[0] * v[1] - u[1] * v[0],
];

/** {a, c} with f(x) = a·x + c, or null when the field is not affine. */
export function affineCoeffs(field) {
  if (!field) return null;
  if (field instanceof AffineField) return { a: field.a, c: field.c };
  // A quadratic whose Hessian vanishes is affine too.
  if (field.H && field.a) {
    for (const row of field.H) for (const v of row) if (Math.abs(v) > 1e-14) return null;
    return { a: field.a, c: field.c };
  }
  return null;
}

function flatten(cons, out = []) {
  for (const con of cons) {
    if (con.kind === 'contract') flatten(con.constraints || [], out);
    else out.push(con);
  }
  return out;
}

/** Disjoint alternatives (each a list of half-spaces a·x <= b) for one rule. */
function alternatives(con) {
  const ac = affineCoeffs(con.field);
  if (!ac) {
    throw new NotPolytopeError(`non-linear rule (${(con.field && con.field.family) || con.kind})`);
  }
  const a = Array.from(ac.a);
  const c = ac.c;
  const na = a.map((v) => -v);
  const le = (t) => ({ a, b: t - c }); // a·x + c <= t
  const ge = (t) => ({ a: na, b: c - t }); // a·x + c >= t
  switch (con.kind) {
    case 'lt':
      return [[le(con.t)]];
    case 'ge':
      return [[ge(con.t)]];
    case 'slabIn':
      return [[ge(con.t), le(con.t2)]];
    case 'slabOut':
      return con.t < con.t2 ? [[le(con.t)], [ge(con.t2)]] : [[]];
    default:
      throw new NotPolytopeError('unknown constraint kind ' + con.kind);
  }
}

/** Expand a constraint list into a disjoint union of convex pieces. */
export function polytopePieces(constraints) {
  let pieces = [[]];
  for (const con of flatten(constraints)) {
    const alts = alternatives(con);
    const next = [];
    for (const p of pieces) for (const a of alts) next.push(p.concat(a));
    if (next.length > MAX_PIECES) throw new NotPolytopeError('too many slabOut pieces');
    pieces = next;
  }
  return pieces;
}

export function isPolytopeRegion(region) {
  if (region.box.lo.length !== 3) return false;
  try {
    polytopePieces(region.constraints);
    return true;
  } catch (e) {
    if (e instanceof NotPolytopeError) return false;
    throw e;
  }
}

function polygonArea(pts, n) {
  const fc = [0, 0, 0];
  for (const p of pts) for (let k = 0; k < 3; k++) fc[k] += p[k] / pts.length;
  const ax = [Math.abs(n[0]), Math.abs(n[1]), Math.abs(n[2])];
  const e = [0, 0, 0];
  e[ax[0] <= ax[1] && ax[0] <= ax[2] ? 0 : ax[1] <= ax[2] ? 1 : 2] = 1;
  let u = cross(n, e);
  const un = Math.hypot(u[0], u[1], u[2]);
  u = [u[0] / un, u[1] / un, u[2] / un];
  const w = cross(n, u);
  const rel = pts.map((p) => [p[0] - fc[0], p[1] - fc[1], p[2] - fc[2]]);
  rel.sort((p, q) => Math.atan2(dot(p, w), dot(p, u)) - Math.atan2(dot(q, w), dot(q, u)));
  let s = 0;
  for (let i = 0; i < rel.length; i++) {
    s += dot(n, cross(rel[i], rel[(i + 1) % rel.length]));
  }
  return 0.5 * Math.abs(s);
}

/** Exact volume of box ∩ {a_i·x <= b_i} in 3D. */
export function convexVolume3(box, halfspaces) {
  const raw = [];
  for (let k = 0; k < 3; k++) {
    const e = [0, 0, 0];
    e[k] = 1;
    raw.push({ n: e, b: box.hi[k] });
    raw.push({ n: [-e[0], -e[1], -e[2]], b: -box.lo[k] });
  }
  for (const h of halfspaces) {
    const norm = Math.hypot(h.a[0], h.a[1], h.a[2]);
    if (!(norm > 1e-14)) {
      if (h.b < 0) return 0; // 0 <= b violated everywhere
      continue;
    }
    raw.push({ n: [h.a[0] / norm, h.a[1] / norm, h.a[2] / norm], b: h.b / norm });
  }
  // Keep only the tightest of parallel, same-direction planes.
  const P = [];
  for (const p of raw) {
    const q = P.find((q) => dot(q.n, p.n) > 1 - 1e-13);
    if (q) q.b = Math.min(q.b, p.b);
    else P.push({ n: p.n, b: p.b });
  }

  let mag = 1;
  for (let k = 0; k < 3; k++) mag = Math.max(mag, Math.abs(box.lo[k]), Math.abs(box.hi[k]));
  const tol = 1e-9 * mag;

  // Vertex enumeration: every feasible intersection of three planes.
  const verts = []; // { x, on: Set<planeIndex> }
  for (let i = 0; i < P.length; i++) {
    for (let j = i + 1; j < P.length; j++) {
      for (let k = j + 1; k < P.length; k++) {
        const c23 = cross(P[j].n, P[k].n);
        const det = dot(P[i].n, c23);
        if (Math.abs(det) < 1e-10) continue;
        const c31 = cross(P[k].n, P[i].n);
        const c12 = cross(P[i].n, P[j].n);
        const x = [0, 1, 2].map((m) => (P[i].b * c23[m] + P[j].b * c31[m] + P[k].b * c12[m]) / det);
        let ok = true;
        for (const p of P)
          if (dot(p.n, x) > p.b + tol) {
            ok = false;
            break;
          }
        if (!ok) continue;
        const hit = verts.find(
          (v) =>
            Math.abs(v.x[0] - x[0]) <= 10 * tol &&
            Math.abs(v.x[1] - x[1]) <= 10 * tol &&
            Math.abs(v.x[2] - x[2]) <= 10 * tol
        );
        if (hit) {
          hit.on.add(i);
          hit.on.add(j);
          hit.on.add(k);
        } else verts.push({ x, on: new Set([i, j, k]) });
      }
    }
  }
  if (verts.length < 4) return 0;

  const c = [0, 0, 0];
  for (const v of verts) for (let m = 0; m < 3; m++) c[m] += v.x[m] / verts.length;

  // Cone decomposition: V = Σ_faces area_f · dist(c, plane_f) / 3.
  let V = 0;
  P.forEach((p, pi) => {
    const h = p.b - dot(p.n, c);
    if (!(h > tol)) return;
    const face = verts
      .filter((v) => v.on.has(pi) || Math.abs(dot(p.n, v.x) - p.b) <= tol)
      .map((v) => v.x);
    if (face.length < 3) return;
    V += (polygonArea(face, p.n) * h) / 3;
  });
  return V;
}

/**
 * Exact measure of a linear region. Throws NotPolytopeError for non-linear
 * rules. The interval carries a roundoff slack only.
 */
export function measurePolytope(region) {
  if (region.box.lo.length !== 3) {
    throw new NotPolytopeError('polytope integration is implemented for d = 3');
  }
  const pieces = polytopePieces(region.constraints);
  let v = 0;
  for (const hs of pieces) v += convexVolume3(region.box, hs);
  const total = boxVolume(region.box);
  v = Math.min(Math.max(v, 0), total);
  const slack = 1e-9 * total;
  return {
    lo: Math.max(0, v - slack),
    hi: Math.min(total, v + slack),
    value: v,
    kind: 'certified',
    method: 'polytope',
    pieces: pieces.length,
    boxesIn: [],
    boxesUnknown: [],
    created: 0,
  };
}

/**
 * Drop-in replacement for FieldBoxTree when region and field are linear:
 * every threshold and slab is answered exactly. refine() is a no-op.
 */
export class PolytopeSweep {
  static supports(region, field) {
    return affineCoeffs(field) !== null && isPolytopeRegion(region);
  }

  constructor(region, field) {
    this.method = 'polytope';
    this.region = region;
    this.field = field;
    this.slack = 1e-9 * boxVolume(region.box);
    this.parent = measurePolytope(region).value;
    this._memo = new Map();
  }

  _vol(con) {
    const key = `${con.kind}:${con.t}:${con.t2}`;
    let v = this._memo.get(key);
    if (v === undefined) {
      v = measurePolytope(this.region.with(con)).value;
      this._memo.set(key, v);
    }
    return v;
  }

  _iv(v) {
    return { lo: Math.max(0, v - this.slack), hi: v + this.slack, kind: 'certified' };
  }

  parentMeasure() {
    return this._iv(this.parent);
  }

  bounds(t) {
    const vl = this._vol(constraint(this.field, 'lt', t));
    return { VL: this._iv(vl), VR: this._iv(Math.max(0, this.parent - vl)) };
  }

  slabBounds(t1, t2) {
    const vl = this._vol(constraint(this.field, 'slabIn', t1, t2));
    return { VL: this._iv(vl), VR: this._iv(Math.max(0, this.parent - vl)) };
  }

  refine() {
    return 0; // already exact
  }
}
