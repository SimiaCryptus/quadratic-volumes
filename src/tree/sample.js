// Use the trained tree as a *generator*: draw points from the fitted
// piecewise-uniform density (idea.md §3.2).
//
// Two things matter for the result to be faithful:
//
//  1. Fair allocation across leaves. Each leaf receives exactly its share
//     of the M points, proportional to its training count n_j, by
//     largest-remainder apportionment. Thin leaves are never dropped and
//     small leaves are not left to multinomial luck.
//
//  2. Sampling the *whole* leaf, not just its certified interior. A thin
//     leaf (slab, shell, branch) may contain no certified-IN box at all:
//     its measure lives in UNKNOWN boxes along the boundary. Drawing only
//     from IN boxes collapses for the same reason root-level Monte Carlo
//     collapses on small regions. Instead the leaf's UNKNOWN boxes are
//     refined locally with the oracle's own vertex/Hessian certificates
//     (OUT pruned, IN banked, UNKNOWN shrunk toward the boundary). Points
//     are then drawn from the resulting disjoint box cover in proportion
//     to box volume:
//       - IN boxes always accept;
//       - UNKNOWN boxes accept only if the leaf region contains the point.
//     That is exact rejection sampling from a tight cover, so samples are
//     uniform on the leaf and acceptance stays high.

import { walkLeaves } from './node.js';
import { MaxHeap } from '../core/heap.js';
import { bisect, boxMaxWidth, boxVolume } from '../geometry/box.js';
import { classify } from '../geometry/oracle.js';
import { IN, OUT } from '../geometry/region.js';

function pick(cum, u) {
  let lo = 0,
    hi = cum.length - 1;
  while (lo < hi) {
    const m = (lo + hi) >> 1;
    if (cum[m] < u) lo = m + 1;
    else hi = m;
  }
  return lo;
}

/** Largest-remainder apportionment of M items by non-negative weights. */
export function apportion(weights, M) {
  const W = weights.reduce((s, w) => s + w, 0);
  const out = new Array(weights.length).fill(0);
  if (!(W > 0) || M <= 0) return out;
  const rem = [];
  let used = 0;
  for (let i = 0; i < weights.length; i++) {
    const exact = (M * weights[i]) / W;
    out[i] = Math.floor(exact);
    used += out[i];
    rem.push([exact - out[i], i]);
  }
  rem.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  for (let k = 0; k < M - used; k++) out[rem[k % rem.length][1]]++;
  return out;
}

/**
 * Build a disjoint box cover of the leaf region: certified-IN boxes plus
 * locally refined UNKNOWN boxes (vertex-certified subdivision).
 */
function buildPool(leaf, { refineBudget, refineLevels }) {
  const region = leaf.region || null;
  const m = leaf.measure || {};
  const cons = region ? region.constraints : [];
  const all = cons.map((_, i) => i);

  const boxes = [];
  const exact = [];
  for (const b of m.boxesIn || []) {
    boxes.push(b);
    exact.push(true);
  }

  let unknown = m.boxesUnknown || [];
  if (!boxes.length && !unknown.length && region) unknown = [region.box];
  if (!region) {
    // No region to test against: the measure's boxes are all we know.
    for (const b of unknown) {
      boxes.push(b);
      exact.push(true);
    }
    return { boxes, exact, region };
  }

  let minW = Infinity;
  for (const b of unknown) minW = Math.min(minW, boxMaxWidth(b));
  const floorW = Number.isFinite(minW) ? minW / Math.pow(2, refineLevels) : 0;

  const heap = new MaxHeap();
  for (const b of unknown) {
    const c = classify(cons, all, b);
    if (c.status === OUT) continue;
    if (c.status === IN) {
      boxes.push(b);
      exact.push(true);
      continue;
    }
    heap.push(boxVolume(b), { box: b, active: c.active });
  }

  let created = 0;
  while (heap.size && created < refineBudget) {
    const n = heap.pop();
    if (boxMaxWidth(n.box) <= floorW) {
      boxes.push(n.box);
      exact.push(false);
      continue;
    }
    for (const child of bisect(n.box)) {
      created++;
      const c = classify(cons, n.active, child);
      if (c.status === OUT) continue;
      if (c.status === IN) {
        boxes.push(child);
        exact.push(true);
      } else heap.push(boxVolume(child), { box: child, active: c.active });
    }
  }
  while (heap.size) {
    const n = heap.pop();
    boxes.push(n.box);
    exact.push(false);
  }
  return { boxes, exact, region };
}

/**
 * Detailed sampler. Returns
 *   { points: Float32Array (k*3), leafIds: Int32Array (k), stats }
 * where k <= M (k < M only if some leaf's rejection budget ran out).
 */
export function sampleFromTreeDetailed(
  tree,
  M,
  rng,
  { refineBudget = 6000, refineLevels = 3, maxTriesFactor = 60 } = {}
) {
  const leaves = [];
  let li = 0;
  for (const L of walkLeaves(tree)) {
    leaves.push({ L, id: li++ });
  }
  const live = leaves.filter(({ L }) => L.n > 0);
  const counts = apportion(
    live.map(({ L }) => L.n),
    Math.max(0, M | 0)
  );

  const pts = new Float32Array(Math.max(0, M | 0) * 3);
  const ids = new Int32Array(Math.max(0, M | 0));
  let w = 0,
    tries = 0,
    rejected = 0,
    shortfall = 0,
    emptyLeaves = 0;

  for (let j = 0; j < live.length; j++) {
    const want = counts[j];
    if (!want) continue;
    const { L, id } = live[j];
    const pool = buildPool(L, { refineBudget, refineLevels });
    const d = pool.boxes.length ? pool.boxes[0].lo.length : 3;
    const cum = new Float64Array(pool.boxes.length);
    let v = 0;
    for (let i = 0; i < pool.boxes.length; i++) {
      v += boxVolume(pool.boxes[i]);
      cum[i] = v;
    }
    if (!(v > 0)) {
      shortfall += want;
      emptyLeaves++;
      continue;
    }

    const x = new Float64Array(d);
    const maxTries = maxTriesFactor * want + 1000;
    let got = 0,
      t = 0;
    while (got < want && t < maxTries) {
      t++;
      const i = pick(cum, rng.uniform() * v);
      const b = pool.boxes[i];
      for (let k = 0; k < d; k++) x[k] = b.lo[k] + (b.hi[k] - b.lo[k]) * rng.uniform();
      if (!pool.exact[i] && !pool.region.contains(x)) {
        rejected++;
        continue;
      }
      for (let k = 0; k < 3; k++) pts[w * 3 + k] = k < d ? x[k] : 0;
      ids[w] = id;
      w++;
      got++;
    }
    tries += t;
    shortfall += want - got;
  }

  return {
    points: pts.slice(0, w * 3),
    leafIds: ids.slice(0, w),
    stats: {
      requested: M,
      drawn: w,
      shortfall,
      emptyLeaves,
      acceptance: tries ? (tries - rejected) / tries : 1,
      leaves: live.length,
    },
  };
}

/** Backwards-compatible: just the point cloud. */
export function sampleFromTree(tree, M, rng, opts) {
  return sampleFromTreeDetailed(tree, M, rng, opts).points;
}
