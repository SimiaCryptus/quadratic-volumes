// Monte Carlo volume integration (idea.md §5.7, Tier 4).
//
// A coarse certified box cover is built first. IN boxes are counted exactly
// and only the uncertain part is sampled, so small regions are not sampled
// from the root (whose acceptance rate would be hopeless). Intervals come
// from an anytime-valid Bernoulli confidence sequence: a Chernoff (KL) bound
// with a union bound over sample counts, δ_m = δ / (m(m+1)). It remains
// valid when the racing loop samples, looks, and samples again.

import { measureBoxes } from './oracle.js';
import { makeRng } from '../core/rng.js';

function klBern(p, q) {
  const e = 1e-15;
  q = Math.min(1 - e, Math.max(e, q));
  let s = 0;
  if (p > 0) s += p * Math.log(p / q);
  if (p < 1) s += (1 - p) * Math.log((1 - p) / (1 - q));
  return s;
}

/** Anytime-valid two-sided confidence sequence for a Bernoulli mean. */
export function bernoulliCS(hits, m, delta = 1e-3) {
  if (!(m > 0)) return { lo: 0, hi: 1 };
  const p = hits / m;
  const L = Math.log((2 * m * (m + 1)) / delta) / m;
  let lo = 0;
  if (p > 0) {
    let a = 0,
      b = p;
    for (let i = 0; i < 60; i++) {
      const q = 0.5 * (a + b);
      if (klBern(p, q) > L) a = q;
      else b = q;
    }
    lo = a;
  }
  let hi = 1;
  if (p < 1) {
    let a = p,
      b = 1;
    for (let i = 0; i < 60; i++) {
      const q = 0.5 * (a + b);
      if (klBern(p, q) > L) b = q;
      else a = q;
    }
    hi = b;
  }
  return { lo, hi };
}

/** Volume-weighted uniform sampling from a disjoint list of boxes. */
export class CoverSampler {
  constructor(boxes) {
    this.boxes = boxes;
    this.cum = new Float64Array(boxes.length);
    let s = 0;
    for (let i = 0; i < boxes.length; i++) {
      let v = 1;
      for (let k = 0; k < boxes[i].lo.length; k++) v *= boxes[i].hi[k] - boxes[i].lo[k];
      s += v;
      this.cum[i] = s;
    }
    this.total = s;
  }
  /** Fill x with a uniform point; return the index of the chosen box. */
  draw(rng, x) {
    const u = rng.uniform() * this.total;
    let lo = 0,
      hi = this.cum.length - 1;
    while (lo < hi) {
      const m = (lo + hi) >> 1;
      if (this.cum[m] < u) lo = m + 1;
      else hi = m;
    }
    const b = this.boxes[lo];
    for (let k = 0; k < b.lo.length; k++) x[k] = b.lo[k] + (b.hi[k] - b.lo[k]) * rng.uniform();
    return lo;
  }
}

/**
 * Monte Carlo bounds on mu(region).
 * opts: samples, delta, seed, coverBoxes, minWidth, collect
 */
export function measureMC(region, opts = {}) {
  const { samples = 4000, delta = 1e-3, seed = 1, minWidth = 1 / 1024, collect = false } = opts;
  const coverBoxes = opts.coverBoxes ?? Math.min(opts.maxBoxes ?? 2000, 2000);
  const cover = measureBoxes(region, { maxBoxes: coverBoxes, minWidth, collect: true });
  const vIn = cover.lo;
  const vUnk = cover.hi - cover.lo;
  const base = {
    method: 'monteCarlo',
    boxesIn: collect ? cover.boxesIn : [],
    boxesUnknown: collect ? cover.boxesUnknown : [],
    created: cover.created,
  };
  if (!(vUnk > 0) || samples <= 0) {
    return { ...base, lo: cover.lo, hi: cover.hi, kind: 'certified', samples: 0 };
  }
  const rng = makeRng(seed);
  const sampler = new CoverSampler(cover.boxesUnknown);
  const x = new Float64Array(region.box.lo.length);
  let hits = 0;
  for (let s = 0; s < samples; s++) {
    sampler.draw(rng, x);
    if (region.contains(x)) hits++;
  }
  const ci = bernoulliCS(hits, samples, delta);
  return {
    ...base,
    lo: vIn + vUnk * ci.lo,
    hi: vIn + vUnk * ci.hi,
    estimate: vIn + (vUnk * hits) / samples,
    kind: 'probabilistic',
    delta,
    samples,
  };
}

/**
 * Drop-in replacement for FieldBoxTree: one shared sample of the node
 * region answers every threshold and slab; refine() draws more samples.
 */
export class MonteCarloSweep {
  constructor(
    region,
    field,
    {
      seed = 1,
      delta = 1e-3,
      coverBoxes = 2000,
      minWidth = 1 / 1024,
      initialSamples = 4000,
      maxSamples = 200000,
      samplesPerBox = 4,
    } = {}
  ) {
    this.method = 'monteCarlo';
    this.region = region;
    this.field = field;
    this.delta = delta;
    this.maxSamples = maxSamples;
    this.samplesPerBox = samplesPerBox;
    this.rng = makeRng(seed);
    this.cover = measureBoxes(region, { maxBoxes: coverBoxes, minWidth, collect: true });
    this.nIn = this.cover.boxesIn.length;
    this.sampler = new CoverSampler(this.cover.boxesIn.concat(this.cover.boxesUnknown));
    this.W = this.sampler.total;
    this.m = 0;
    this.vals = [];
    this.sorted = null;
    this._x = new Float64Array(region.box.lo.length);
    this._draw(initialSamples);
  }

  _draw(k) {
    if (!(this.W > 0)) return;
    const x = this._x;
    for (let s = 0; s < k; s++) {
      const i = this.sampler.draw(this.rng, x);
      this.m++;
      if (i >= this.nIn && !this.region.contains(x)) continue;
      this.vals.push(this.field.eval(x));
    }
    this.sorted = null;
  }

  _countBelow(t) {
    if (!this.sorted) this.sorted = Float64Array.from(this.vals).sort();
    const a = this.sorted;
    let lo = 0,
      hi = a.length;
    while (lo < hi) {
      const m = (lo + hi) >> 1;
      if (a[m] < t) lo = m + 1;
      else hi = m;
    }
    return lo;
  }

  _iv(k) {
    if (!(this.W > 0)) return { lo: 0, hi: 0, kind: 'certified' };
    const ci = bernoulliCS(k, this.m, this.delta);
    return { lo: this.W * ci.lo, hi: this.W * ci.hi, kind: 'probabilistic', delta: this.delta };
  }

  parentMeasure() {
    const iv = this._iv(this.vals.length);
    // Intersecting with the certified cover bracket keeps the guarantee.
    return {
      ...iv,
      lo: Math.max(iv.lo, this.cover.lo),
      hi: Math.min(iv.hi, this.cover.hi),
    };
  }

  bounds(t) {
    const k = this._countBelow(t);
    return { VL: this._iv(k), VR: this._iv(this.vals.length - k) };
  }

  slabBounds(t1, t2) {
    const k = this._countBelow(t2) - this._countBelow(t1);
    return { VL: this._iv(k), VR: this._iv(this.vals.length - k) };
  }

  /** "Refinement" = more samples; budget is in box-equivalents. */
  refine(_thresholds, budget = 1000) {
    if (!(this.W > 0) || this.m >= this.maxSamples) return 0;
    const k = Math.min(budget * this.samplesPerBox, this.maxSamples - this.m);
    if (k <= 0) return 0;
    this._draw(k);
    return Math.max(1, Math.ceil(k / this.samplesPerBox));
  }
}
