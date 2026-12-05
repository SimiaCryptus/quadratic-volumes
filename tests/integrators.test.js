// The two alternative integrators: exact polytope (linear rules only) and
// Monte Carlo with anytime-valid intervals.

import { describe, it, assert, assertClose, note } from './run.js';
import { makeRng } from '../src/core/rng.js';
import { unitBox, makeBox } from '../src/geometry/box.js';
import { AffineField, axisField } from '../src/geometry/predicates/affine.js';
import { QuadraticField } from '../src/geometry/predicates/quadratic.js';
import { Region, constraint, complementConstraint } from '../src/geometry/region.js';
import { measure, measureBoxes } from '../src/geometry/oracle.js';
import {
  measurePolytope,
  isPolytopeRegion,
  PolytopeSweep,
  NotPolytopeError,
} from '../src/geometry/polytope.js';
import { measureMC, bernoulliCS, MonteCarloSweep } from '../src/geometry/monteCarlo.js';
import { trainTree } from '../src/tree/train.js';
import noisyPlane from '../datasets/noisyPlane.js';

const SLAB_TRUTH = 0.448 / 3; // Irwin-Hall: 1.4 <= x+y+z < 1.6
const ball = (r = 0.3) =>
  new QuadraticField(
    [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ],
    [-1, -1, -1],
    0.75 - r * r
  );

describe('polytope integrator: exact linear volumes', () => {
  it('cube, axis cut, corner simplex', () => {
    const cube = new Region(unitBox(3));
    assertClose(measurePolytope(cube).value, 1, 1e-12, 'cube');
    const cut = cube.with(constraint(axisField(0), 'lt', 0.3));
    assertClose(measurePolytope(cut).value, 0.3, 1e-12, 'x<0.3');
    const simplex = cube.with(constraint(new AffineField([1, 1, 1], 0), 'lt', 1));
    assertClose(measurePolytope(simplex).value, 1 / 6, 1e-12, 'x+y+z<1');
  });

  it('slabIn and slabOut are exact and complementary', () => {
    const f = new AffineField([1, 1, 1], 0);
    const s = constraint(f, 'slabIn', 1.4, 1.6);
    const cube = new Region(unitBox(3));
    assertClose(measurePolytope(cube.with(s)).value, SLAB_TRUTH, 1e-12, 'slabIn');
    const out = measurePolytope(cube.with(complementConstraint(s)));
    assertClose(out.value, 1 - SLAB_TRUTH, 1e-12, 'slabOut');
    assert(out.pieces === 2, 'slabOut should expand into 2 pieces');
  });

  it('empty and degenerate regions measure 0', () => {
    const cube = new Region(unitBox(3));
    const empty = cube.withAll([
      constraint(axisField(0), 'lt', 0.2),
      constraint(axisField(0), 'ge', 0.8),
    ]);
    assert(measurePolytope(empty).value === 0, 'disjoint cuts');
    const corner = cube.with(constraint(new AffineField([1, 1, 1], 0), 'lt', 0));
    assert(measurePolytope(corner).value < 1e-12, 'touches only a corner');
  });

  it('contract constraints are flattened', () => {
    const cons = [];
    const lo = [0.1, 0.2, 0.3],
      hi = [0.6, 0.45, 0.9];
    for (let k = 0; k < 3; k++) {
      cons.push(constraint(axisField(k), 'ge', lo[k]));
      cons.push(constraint(axisField(k), 'lt', hi[k]));
    }
    const r = new Region(unitBox(3), [{ kind: 'contract', constraints: cons, field: null }]);
    assertClose(measurePolytope(r).value, 0.5 * 0.25 * 0.6, 1e-12, 'bbox');
  });

  it('random oblique polytopes lie inside the certified box bracket', () => {
    const rng = makeRng(31);
    for (let t = 0; t < 30; t++) {
      const lo = [0, 1, 2].map(() => rng.range(-0.5, 0.3));
      const box = makeBox(
        lo,
        lo.map((v) => v + rng.range(0.3, 1))
      );
      const cons = [];
      for (let k = 0; k < 1 + rng.int(4); k++) {
        const f = new AffineField([rng.range(-1, 1), rng.range(-1, 1), rng.range(-1, 1)], 0);
        const kinds = ['lt', 'ge', 'slabIn', 'slabOut'];
        const kind = kinds[rng.int(4)];
        const t1 = rng.range(-0.6, 0.6);
        cons.push(constraint(f, kind, t1, t1 + rng.range(0.05, 0.6)));
      }
      const r = new Region(box, cons);
      const exact = measurePolytope(r).value;
      const b = measureBoxes(r, { minWidth: 1 / 64, maxBoxes: 200000 });
      assert(
        b.lo - 1e-9 <= exact && exact <= b.hi + 1e-9,
        `case ${t}: ${exact} outside [${b.lo}, ${b.hi}]`
      );
    }
    note('30 random polytopes inside their certified brackets');
  });

  it('non-linear rules are rejected and measure() falls back to boxes', () => {
    const r = new Region(unitBox(3), [constraint(ball(), 'lt', 0)]);
    assert(!isPolytopeRegion(r), 'ball is not a polytope');
    let threw = false;
    try {
      measurePolytope(r);
    } catch (e) {
      threw = e instanceof NotPolytopeError;
    }
    assert(threw, 'expected NotPolytopeError');
    const m = measure(r, { method: 'polytope', minWidth: 1 / 64, maxBoxes: 200000 });
    const truth = (4 / 3) * Math.PI * 0.027;
    assert(m.fallback === 'polytope' && m.method === 'boxes', 'fallback not tagged');
    assert(m.lo <= truth && truth <= m.hi, 'fallback bracket wrong');
  });

  it('PolytopeSweep answers thresholds exactly and never refines', () => {
    const region = new Region(unitBox(3), [constraint(axisField(2), 'lt', 0.8)]);
    const f = new AffineField([0.6, -0.5, 0.3], -0.05);
    const sw = new PolytopeSweep(region, f);
    for (const t of [-0.2, 0, 0.1, 0.3]) {
      const b = sw.bounds(t);
      const direct = measurePolytope(region.with(constraint(f, 'lt', t))).value;
      assert(b.VL.lo <= direct && direct <= b.VL.hi, 'VL not exact');
      assertClose(b.VL.lo + b.VR.lo, 0.8, 1e-8, `VL+VR at t=${t}`);
    }
    assert(sw.refine([0], 1000) === 0, 'polytope refine should be a no-op');
  });
});

describe('Monte Carlo integrator', () => {
  it('bernoulliCS contains the empirical mean and stays in [0,1]', () => {
    for (const [h, m] of [
      [0, 100],
      [100, 100],
      [37, 200],
      [1, 5000],
    ]) {
      const c = bernoulliCS(h, m, 1e-3);
      assert(c.lo >= 0 && c.hi <= 1 && c.lo <= h / m && h / m <= c.hi, `${h}/${m}`);
    }
    const a = bernoulliCS(500, 1000),
      b = bernoulliCS(5000, 10000);
    assert(b.hi - b.lo < a.hi - a.lo, 'interval must shrink with m');
  });

  it('covers the true ball volume across seeds', () => {
    const r = new Region(unitBox(3), [constraint(ball(), 'lt', 0)]);
    const truth = (4 / 3) * Math.PI * 0.027;
    let covered = 0,
      width = 0;
    const runs = 40;
    for (let s = 1; s <= runs; s++) {
      const m = measureMC(r, { samples: 2000, delta: 0.05, seed: s, coverBoxes: 300 });
      assert(m.kind === 'probabilistic', 'MC result must be probabilistic');
      if (m.lo <= truth && truth <= m.hi) covered++;
      width += (m.hi - m.lo) / runs;
    }
    note(`coverage ${covered}/${runs}, mean width ${width.toFixed(4)}, truth ${truth.toFixed(4)}`);
    assert(covered >= runs - 1, 'coverage below nominal');
  });

  it('a fully certified region returns a certified point interval', () => {
    const m = measure(new Region(unitBox(3)), { method: 'monteCarlo' });
    assert(m.kind === 'certified' && m.lo === 1 && m.hi === 1, `[${m.lo}, ${m.hi}]`);
  });

  it('MonteCarloSweep brackets threshold volumes and tightens on refine', () => {
    const region = new Region(unitBox(3));
    const sw = new MonteCarloSweep(region, axisField(0), {
      seed: 3,
      delta: 1e-3,
      initialSamples: 2000,
    });
    const w0 = sw.bounds(0.3).VL;
    sw.refine([0.3], 5000);
    const w1 = sw.bounds(0.3).VL;
    note(
      `VL(0.3): [${w0.lo.toFixed(4)}, ${w0.hi.toFixed(4)}] -> [${w1.lo.toFixed(4)}, ${w1.hi.toFixed(4)}]`
    );
    assert(w0.lo <= 0.3 && 0.3 <= w0.hi && w1.lo <= 0.3 && 0.3 <= w1.hi, 'truth outside');
    assert(w1.hi - w1.lo < w0.hi - w0.lo, 'refine did not tighten');
    const s = sw.slabBounds(0.2, 0.5).VL;
    assert(s.lo <= 0.3 && 0.3 <= s.hi, 'slab outside');
  });
});

describe('integrators end-to-end', () => {
  const xs = noisyPlane.generate({ w: 0.01 }, makeRng(1), 3000);
  const base = {
    vEps: 2 ** -30,
    maxDepth: 1,
    nMin: 200,
    families: ['tightBox', 'affinePCA'],
    slabs: true,
    maxThresholds: 16,
    raceBudget: 2000,
    measureOpts: { maxBoxes: 40000, minWidth: 1 / 64 },
    treeOpts: { maxBoxes: 40000, minWidth: 1 / 64, initialBoxes: 2000 },
  };

  it('polytope training gives exact split volumes', () => {
    const { tree, stats } = trainTree(xs, { ...base, integrator: 'polytope' });
    assert(stats.splits === 1, 'expected the root split');
    note(`root: ${tree.label}, VL=[${tree.VL.lo}, ${tree.VL.hi}]`);
    assert(tree.VL.hi - tree.VL.lo < 1e-6, 'polytope VL should be exact');
  });

  it('Monte Carlo training splits with probabilistic gain intervals', () => {
    const { tree, stats } = trainTree(xs, { ...base, integrator: 'monteCarlo', mcSamples: 3000 });
    assert(stats.splits === 1, 'expected the root split');
    note(`root: ${tree.label}, G∈[${tree.gain.lo.toFixed(1)}, ${tree.gain.hi.toFixed(1)}]`);
    assert(tree.gain.kind === 'probabilistic', 'gain provenance should be probabilistic');
  });
});
