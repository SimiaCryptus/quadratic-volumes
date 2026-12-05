// Geometry plumbing: region certificates vs pointwise truth, complements,
// conditional measure, serialization, surface extraction, tightBox.

import { describe, it, assert, note } from './run.js';
import { makeRng } from '../src/core/rng.js';
import { makeBox, unitBox, boxVolume } from '../src/geometry/box.js';
import { AffineField, axisField } from '../src/geometry/predicates/affine.js';
import { QuadraticField } from '../src/geometry/predicates/quadratic.js';
import { fieldToJSON, fieldFromJSON } from '../src/geometry/predicates/serialize.js';
import {
  Region,
  constraint,
  constraintStatus,
  constraintHolds,
  complementConstraint,
  IN,
  OUT,
} from '../src/geometry/region.js';
import { measure, conditional } from '../src/geometry/oracle.js';
import { marchingTets } from '../src/geometry/tetmesh.js';
import { tightBox } from '../src/generators/tightBox.js';

function randomQuad(rng) {
  const Q = [0, 1, 2].map(() => [0, 1, 2].map(() => rng.range(-1, 1)));
  return new QuadraticField(
    Q,
    [0, 1, 2].map(() => rng.range(-1, 1)),
    rng.range(-0.5, 0.5)
  );
}

function randomSubBox(rng) {
  const lo = [],
    hi = [];
  for (let i = 0; i < 3; i++) {
    const a = rng.range(0, 0.9);
    lo.push(a);
    hi.push(Math.min(1, a + rng.range(0.01, 0.4)));
  }
  return makeBox(lo, hi);
}

describe('geometry: region certificates', () => {
  it('IN/OUT box status agrees with pointwise evaluation (all kinds)', () => {
    const rng = makeRng(404);
    const x = new Float64Array(3);
    let certified = 0;
    for (let t = 0; t < 300; t++) {
      const f = randomQuad(rng);
      const box = randomSubBox(rng);
      const r = f.range(box);
      const t1 = rng.range(r.lo - 0.2, r.hi + 0.2);
      const t2 = t1 + rng.range(0, 0.5);
      for (const kind of ['lt', 'ge', 'slabIn', 'slabOut']) {
        const con = constraint(f, kind, t1, t2);
        const s = constraintStatus(con, box);
        if (s !== IN && s !== OUT) continue;
        certified++;
        for (let k = 0; k < 100; k++) {
          for (let i = 0; i < 3; i++) x[i] = box.lo[i] + (box.hi[i] - box.lo[i]) * rng.uniform();
          assert(
            constraintHolds(con, x) === (s === IN),
            `${kind} certified ${s} but a sample disagrees`
          );
        }
      }
    }
    note(`${certified} certified (box, constraint) pairs checked`);
    assert(certified > 100, 'too few certified cases to be meaningful');
  });

  it('complementConstraint partitions every point', () => {
    const rng = makeRng(77);
    const f = new AffineField([0.3, -0.7, 0.2], 0.1);
    const x = new Float64Array(3);
    for (const kind of ['lt', 'ge', 'slabIn', 'slabOut']) {
      const c = constraint(f, kind, -0.1, 0.2);
      const cc = complementConstraint(c);
      assert(complementConstraint(cc).kind === kind, 'complement not an involution');
      for (let k = 0; k < 500; k++) {
        for (let i = 0; i < 3; i++) x[i] = rng.uniform();
        assert(constraintHolds(c, x) !== constraintHolds(cc, x), `${kind}: not a partition`);
      }
    }
  });

  it('Region.contains respects both box and constraints', () => {
    const r = new Region(unitBox(3), [constraint(axisField(1), 'lt', 0.5)]);
    assert(r.contains([0.2, 0.3, 0.9]), 'should contain');
    assert(!r.contains([0.2, 0.7, 0.9]), 'violates constraint');
    assert(!r.contains([1.2, 0.3, 0.9]), 'outside box');
  });
});

describe('geometry: conditional measure', () => {
  it('P(x<0.5 | y<0.5) = 0.5 exactly on dyadic cuts... within one layer', () => {
    const A = new Region(unitBox(3), [constraint(axisField(0), 'lt', 0.5)]);
    const B = new Region(unitBox(3), [constraint(axisField(1), 'lt', 0.5)]);
    const c = conditional(A, B, { minWidth: 1 / 32, maxBoxes: 200000 });
    note(`P(A|B) ∈ [${c.lo.toFixed(4)}, ${c.hi.toFixed(4)}]`);
    assert(c.lo <= 0.5 && 0.5 <= c.hi, 'truth outside');
    assert(c.lo >= 0 && c.hi <= 1, 'not a probability interval');
  });

  it('conditioning on the whole cube returns the plain measure bracket', () => {
    const A = new Region(unitBox(3), [constraint(axisField(0), 'lt', 0.3)]);
    const c = conditional(A, new Region(unitBox(3)));
    assert(c.lo <= 0.3 && 0.3 <= c.hi, `[${c.lo}, ${c.hi}]`);
  });
});

describe('geometry: serialization and surfaces', () => {
  it('fields round-trip through JSON with identical values', () => {
    const rng = makeRng(12);
    const fs = [new AffineField([0.2, -1, 3], 0.4), randomQuad(rng), randomQuad(rng)];
    for (const f of fs) {
      const g = fieldFromJSON(JSON.parse(JSON.stringify(fieldToJSON(f))));
      for (let k = 0; k < 50; k++) {
        const x = [rng.uniform(), rng.uniform(), rng.uniform()];
        assert(Math.abs(f.eval(x) - g.eval(x)) < 1e-12, 'eval mismatch after round-trip');
      }
      assert(g.paramCount === f.paramCount, 'paramCount lost');
    }
  });

  it('marching tetrahedra vertices lie on the level set', () => {
    const f = new QuadraticField(
      [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
      ],
      [-1, -1, -1],
      0.75 - 0.09
    );
    const pos = marchingTets(f, unitBox(3), 0, 24);
    assert(pos.length > 0 && pos.length % 9 === 0, 'expected whole triangles');
    let worst = 0;
    for (let i = 0; i < pos.length; i += 3) {
      worst = Math.max(worst, Math.abs(f.eval([pos[i], pos[i + 1], pos[i + 2]])));
    }
    note(`${pos.length / 9} triangles, max |f| = ${worst.toExponential(2)}`);
    assert(worst < 2e-3, 'vertex too far from surface');
  });
});

describe('geometry: tightBox contraction', () => {
  it('contains every point and has the bounding-box volume', () => {
    const rng = makeRng(21);
    const N = 500,
      pts = new Float64Array(N * 3),
      idx = [];
    for (let i = 0; i < N; i++) {
      pts[i * 3] = 0.25 + 0.5 * rng.uniform();
      pts[i * 3 + 1] = 0.125 + 0.25 * rng.uniform();
      pts[i * 3 + 2] = rng.uniform();
      idx.push(i);
    }
    const [cand] = tightBox.propose({ points: pts, idx, d: 3 });
    const con = { kind: 'contract', constraints: cand.constraints };
    for (const i of idx) {
      assert(constraintHolds(con, pts.subarray(i * 3, i * 3 + 3)), `point ${i} outside`);
    }
    const lo = [Infinity, Infinity, Infinity],
      hi = [-Infinity, -Infinity, -Infinity];
    for (const i of idx)
      for (let k = 0; k < 3; k++) {
        lo[k] = Math.min(lo[k], pts[i * 3 + k]);
        hi[k] = Math.max(hi[k], pts[i * 3 + k]);
      }
    const truth = boxVolume(makeBox(lo, hi));
    const m = measure(new Region(unitBox(3)).withAll(cand.constraints), {
      minWidth: 1 / 128,
      maxBoxes: 400000,
    });
    note(`bbox volume ${truth.toFixed(5)} ∈ [${m.lo.toFixed(5)}, ${m.hi.toFixed(5)}]`);
    assert(m.lo <= truth + 1e-9 && truth <= m.hi + 1e-9, 'bbox volume outside interval');
  });
});
