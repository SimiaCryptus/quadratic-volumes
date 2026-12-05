// Model-level behaviour: hand-checked code length on a tiny tree, density
// normalization, the sieve sampler, profile, generators, baselines, and an
// end-to-end plane-law recovery.

import { describe, it, assert, assertClose, note } from './run.js';
import { makeRng } from '../src/core/rng.js';
import { log2 } from '../src/core/special.js';
import { unitBox, makeBox } from '../src/geometry/box.js';
import { axisField } from '../src/geometry/predicates/affine.js';
import { Region, constraint, complementConstraint } from '../src/geometry/region.js';
import { measure } from '../src/geometry/oracle.js';
import { makeLeaf, makeNode, countNodes } from '../src/tree/node.js';
import { evaluate, density } from '../src/tree/evaluate.js';
import { sampleFromTree } from '../src/tree/sample.js';
import { profile, estimatedCodim } from '../src/tree/profile.js';
import { candidateThresholds } from '../src/tree/sweep.js';
import { race } from '../src/tree/race.js';
import { trainTree } from '../src/tree/train.js';
import { recover } from '../src/tree/recovery.js';
import { affinePCA } from '../src/generators/affinePCA.js';
import { quadEllipsoid } from '../src/generators/quadEllipsoid.js';
import { quadImplicit } from '../src/generators/quadImplicit.js';
import { mdlHistogram } from '../src/baselines/mdlHistogram.js';
import uniform from '../datasets/uniform.js';
import noisyPlane from '../datasets/noisyPlane.js';
import shell from '../datasets/shell.js';

const V_EPS = 2 ** -30;

function twoLeafTree() {
  const root = new Region(unitBox(3));
  const con = constraint(axisField(0), 'lt', 0.5);
  const half = (a, b) => ({ lo: 0.5, hi: 0.5, boxesIn: [makeBox([a, 0, 0], [b, 1, 1])] });
  const left = makeLeaf({
    region: root.with(con),
    idx: [0, 1, 2],
    measure: half(0, 0.5),
    depth: 1,
  });
  const right = makeLeaf({ region: root, idx: [3], measure: half(0.5, 1), depth: 1 });
  return makeNode({
    constraint: con,
    cost: 2,
    gain: { lo: 1, hi: 1 },
    left,
    right,
    depth: 0,
    family: 'axis',
    label: 'x',
    VL: { lo: 0.5, hi: 0.5 },
    VR: { lo: 0.5, hi: 0.5 },
  });
}

describe('model: evaluation by hand', () => {
  it('single leaf over the cube costs exactly 30 bits/point', () => {
    const leaf = makeLeaf({
      region: new Region(unitBox(3)),
      idx: [0, 1],
      measure: { lo: 1, hi: 1 },
      depth: 0,
    });
    const xs = Float64Array.from([0.1, 0.2, 0.3, 0.9, 0.8, 0.7]);
    const ev = evaluate(leaf, xs, [0, 1], { vEps: V_EPS });
    assertClose(ev.bitsPerPoint, 30, 1e-12, 'single-leaf cost');
  });

  it('two-leaf tree matches KT-smoothed leaf codes + residual address', () => {
    const tree = twoLeafTree();
    const xs = Float64Array.from([0.2, 0.5, 0.5, 0.7, 0.5, 0.5]);
    const ev = evaluate(tree, xs, [0, 1], { vEps: V_EPS });
    // p_L = 3.5/5, p_R = 1.5/5; residual log2(0.5 / 2^-30) = 29
    const expect = (-log2(0.7) + 29 + (-log2(0.3) + 29)) / 2;
    assertClose(ev.bitsPerPoint, expect, 1e-10, 'two-leaf cost');
  });

  it('piecewise-uniform density integrates to 1', () => {
    const tree = twoLeafTree();
    const dl = density(tree, [0.25, 0.5, 0.5], { vEps: V_EPS });
    const dr = density(tree, [0.75, 0.5, 0.5], { vEps: V_EPS });
    assertClose(dl, 1.5, 1e-12, 'left density');
    assertClose(dr * 0.5 + dl * 0.5, 1, 1e-12, '∫ f̂');
  });

  it('sieve samples follow leaf point shares', () => {
    const s = sampleFromTree(twoLeafTree(), 4000, makeRng(3));
    let left = 0;
    for (let k = 0; k < 4000; k++) if (s[k * 3] < 0.5) left++;
    note(`left fraction = ${(left / 4000).toFixed(3)} (expected 0.75)`);
    assert(left === 3000, 'apportionment should give exactly 3000 left points');
  });

  it('sieve fills thin leaves that have no certified-IN boxes', () => {
    const root = new Region(unitBox(3));
    const slab = constraint(axisField(0), 'slabIn', 0.49, 0.51);
    const inReg = root.with(slab),
      outReg = root.with(complementConstraint(slab));
    const mo = { minWidth: 1 / 16, maxBoxes: 100000, collect: true };
    const mIn = measure(inReg, mo),
      mOut = measure(outReg, mo);
    assert(mIn.boxesIn.length === 0, 'test needs a leaf with no IN boxes');
    const tree = makeNode({
      constraint: slab,
      cost: 2,
      gain: { lo: 1, hi: 1 },
      depth: 0,
      family: 'axis',
      label: 'slab',
      VL: mIn,
      VR: mOut,
      left: makeLeaf({ region: inReg, idx: [0, 1, 2], measure: mIn, depth: 1 }),
      right: makeLeaf({ region: outReg, idx: [3], measure: mOut, depth: 1 }),
    });
    const s = sampleFromTree(tree, 4000, makeRng(9));
    assert(s.length === 4000 * 3, `drew ${s.length / 3} of 4000`);
    let inSlab = 0;
    for (let k = 0; k < 4000; k++) {
      const x = s[k * 3];
      if (x >= 0.49 && x < 0.51) inSlab++;
    }
    note(`points in thin slab leaf = ${inSlab} (expected 3000)`);
    assert(Math.abs(inSlab - 3000) <= 2, 'thin leaf lost its share');
  });

  it('profile records one-bit drops and no collapses', () => {
    const paths = profile(twoLeafTree(), { vEps: V_EPS });
    assert(paths.length === 2 && paths[0].n === 3, 'paths missing or unsorted');
    for (const p of paths) assertClose(p.totalDrop, 1, 1e-12, 'drop');
    assert(estimatedCodim(paths) === 0, 'halving the cube is not a collapse');
  });
});

describe('model: sweep and race edge cases', () => {
  it('candidateThresholds are strictly increasing interior midpoints', () => {
    const z = Float64Array.from({ length: 100 }, (_, i) => i);
    const ts = candidateThresholds(z, 16);
    assert(ts.length > 0 && ts.length <= 16, `got ${ts.length}`);
    for (let i = 0; i < ts.length; i++) {
      assert(ts[i] > 0 && ts[i] < 99, 'threshold not interior');
      if (i) assert(ts[i] > ts[i - 1], 'not increasing');
    }
    assert(
      candidateThresholds(new Float64Array(50).fill(3)).length === 0,
      'constant field should yield no thresholds'
    );
  });

  it('race handles empty and single-candidate inputs', () => {
    assert(race([]).winner === null, 'empty race must have no winner');
    const one = {
      label: 'a',
      family: 'axis',
      frozen: true,
      evaluate: () => ({ gain: { lo: 3, hi: 5 } }),
      refine: () => 0,
    };
    const r = race([one]);
    assert(r.winner && r.winner.gain.lo === 3 && r.boxesSpent === 0, 'single candidate');
  });
});

describe('model: generators find their laws', () => {
  it('affinePCA smallest direction is the plane normal', () => {
    const xs = noisyPlane.generate({ w: 0.01 }, makeRng(1), 3000);
    const idx = [...Array(3000).keys()];
    const cands = affinePCA.propose({ points: xs, idx, d: 3 });
    const a = cands[2].field.a,
      n = noisyPlane.truth.normal;
    const cos =
      Math.abs(a[0] * n[0] + a[1] * n[1] + a[2] * n[2]) / Math.hypot(...a) / Math.hypot(...n);
    note(`|cos(normal)| = ${cos.toFixed(6)}`);
    assert(cos > 0.999, 'normal not recovered');
  });

  it('quadEllipsoid is convex and vanishes at the mean', () => {
    const xs = shell.generate({ r: 0.3, w: 0.01 }, makeRng(2), 2000);
    const idx = [...Array(2000).keys()];
    const [c] = quadEllipsoid.propose({ points: xs, idx, d: 3 });
    const m = [0, 1, 2].map((k) => idx.reduce((s, i) => s + xs[i * 3 + k], 0) / idx.length);
    assert(c.field.curvature === 'convex', 'Mahalanobis field must be convex');
    assert(Math.abs(c.field.eval(m)) < 1e-6, `f(mean) = ${c.field.eval(m)}`);
  });

  it('quadImplicit hugs the shell far tighter than random points', () => {
    const xs = shell.generate({ r: 0.3, w: 0.01 }, makeRng(4), 3000);
    const idx = [...Array(3000).keys()];
    const [c] = quadImplicit.propose({ points: xs, idx, d: 3 });
    assert(c.field.curvature !== 'indefinite', 'sphere fit should be definite');
    const med = (a) => a.sort((p, q) => p - q)[a.length >> 1];
    const onData = med(idx.map((i) => Math.abs(c.field.eval(xs.subarray(i * 3, i * 3 + 3)))));
    const rng = makeRng(5);
    const offData = med(
      Array.from({ length: 2000 }, () =>
        Math.abs(c.field.eval([rng.uniform(), rng.uniform(), rng.uniform()]))
      )
    );
    note(`median |g|: data ${onData.toExponential(2)}, uniform ${offData.toExponential(2)}`);
    assert(onData < 0.2 * offData, 'implicit quadric does not fit the shell');
  });
});

describe('model: baselines and end-to-end', () => {
  it('MDL histogram on uniform data stays at ~30 bits/point', () => {
    const N = 6000,
      xs = uniform.generate({}, makeRng(6), N);
    const tr = [...Array(4800).keys()],
      te = [...Array(1200).keys()].map((i) => i + 4800);
    const h = mdlHistogram(xs, tr, te, { vEps: V_EPS });
    note(`${h.name}: ${h.bitsPerPoint.toFixed(4)} bits/pt`);
    assert(h.bitsPerPoint > 29.95 && h.bitsPerPoint < 30.1, 'histogram found fake structure');
  });

  it('training on noisy-plane accepts an affine slab aligned with the law', () => {
    const N = 4000,
      xs = noisyPlane.generate({ w: 0.01 }, makeRng(1), N);
    const { tree, stats } = trainTree(xs, {
      vEps: V_EPS,
      maxDepth: 1,
      nMin: 200,
      families: ['tightBox', 'affinePCA'],
      slabs: true,
      maxThresholds: 16,
      measureOpts: { maxBoxes: 40000, minWidth: 1 / 64 },
      treeOpts: { maxBoxes: 40000, minWidth: 1 / 64, initialBoxes: 3000 },
    });
    const rec = recover(tree, noisyPlane.truth);
    note(`splits=${countNodes(tree).splits}, root=${tree.family}: ${tree.label ?? ''}`);
    assert(stats.splits === 1, 'expected exactly the root split');
    assert(rec && rec.matched, 'no affine constraint accepted');
    note(`angle error ${rec.best.angleDeg.toFixed(3)}°, width ${rec.best.width}`);
    assert(rec.best.angleDeg < 3, `angle error ${rec.best.angleDeg}°`);
  });
});
