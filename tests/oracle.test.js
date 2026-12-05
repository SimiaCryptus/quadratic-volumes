// Tests 9 (affine cases) and 11 of plan.md §9.
//
// Two facts about the certified oracle shape these expectations:
//  * Bisection is dyadic, so a non-dyadic face such as x = 0.1 always leaves
//    one straddling layer of boxes of side h = minWidth.
//  * Certificates are strict: for `f < t` a box is IN only when max f < t, so
//    a box whose face lies exactly on x = t stays UNKNOWN (measure-zero face,
//    but the certificate does not exploit that).
// Hence for an axis cut x < t at resolution h the certified interval is
// exactly [(ceil(t/h) - 1) h, ceil(t/h) h], given enough budget.
// For an oblique plane, straddling boxes fill a slab of thickness
// h * sum|a_i| / |a|, so the gap is ~ area * h * sum|a_i| / |a|.

import { describe, it, assert, assertClose, note } from './run.js';
import { unitBox } from '../src/geometry/box.js';
import { AffineField, axisField } from '../src/geometry/predicates/affine.js';
import { Region, constraint } from '../src/geometry/region.js';
import { measure } from '../src/geometry/oracle.js';
import { FieldBoxTree } from '../src/geometry/fieldBoxTree.js';

// Irwin-Hall (n = 3) volume of { 1.4 <= x+y+z < 1.6 } in the unit cube.
const SLAB_TRUTH = 0.448 / 3;

describe('9. monotone tightening and analytic volumes (affine)', () => {
  it('axis cut x < t: interval is exactly one dyadic layer wide', () => {
    const h = 1 / 64;
    for (const t of [0.1, 0.25, 0.3, 0.5, 0.75]) {
      const r = new Region(unitBox(3), [constraint(axisField(0), 'lt', t)]);
      const m = measure(r, { maxBoxes: 400000, minWidth: h });
      const k = Math.ceil(t / h - 1e-12);
      const lo = (k - 1) * h,
        hi = k * h;
      note(
        `x<${t}: [${m.lo.toFixed(6)}, ${m.hi.toFixed(6)}] ` +
          `expected [${lo.toFixed(6)}, ${hi.toFixed(6)}], created=${m.created}`
      );
      assert(m.lo <= t + 1e-12 && t <= m.hi + 1e-12, 'truth outside interval');
      assertClose(m.lo, lo, 1e-12, `t=${t} lower`);
      assertClose(m.hi, hi, 1e-12, `t=${t} upper`);
    }
  });

  it('a budget-starved run is looser but still certified', () => {
    const t = 0.1;
    const r = new Region(unitBox(3), [constraint(axisField(0), 'lt', t)]);
    const m = measure(r, { maxBoxes: 2000, minWidth: 1 / 256 });
    note(`maxBoxes=2000: [${m.lo.toFixed(6)}, ${m.hi.toFixed(6)}], created=${m.created}`);
    assert(m.created <= 2001, 'budget not respected');
    assert(m.lo <= t + 1e-12 && t <= m.hi + 1e-12, 'truth outside interval');
  });

  it('oblique half-space ∩ cube: contains truth, gap ≈ 1.5h, halves with h', () => {
    // x + y + z < 1 cuts a corner simplex of volume 1/6.
    // Theory: gap ≈ (√3/2) * h * 3/√3 = 1.5 h.
    const f = new AffineField([1, 1, 1], 0);
    const r = new Region(unitBox(3), [constraint(f, 'lt', 1)]);
    const truth = 1 / 6;
    let plo = -Infinity,
      phi = Infinity,
      pgap = null;
    for (const mw of [1 / 8, 1 / 16, 1 / 32, 1 / 64]) {
      const m = measure(r, { maxBoxes: 400000, minWidth: mw });
      const gap = m.hi - m.lo;
      note(
        `h=${mw}: [${m.lo.toFixed(6)}, ${m.hi.toFixed(6)}] gap=${gap.toExponential(3)} ` +
          `(theory ≈ ${(1.5 * mw).toExponential(3)})`
      );
      assert(m.lo <= truth + 1e-12 && truth <= m.hi + 1e-12, 'truth outside interval');
      assert(m.lo >= plo - 1e-12, 'lower bound decreased');
      assert(m.hi <= phi + 1e-12, 'upper bound increased');
      assert(gap <= 2 * mw, `gap ${gap} exceeds 2h = ${2 * mw}`);
      if (pgap !== null) {
        assert(gap / pgap < 0.6, `gap ratio ${gap / pgap} does not ~halve`);
      }
      plo = m.lo;
      phi = m.hi;
      pgap = gap;
    }
  });

  it('slab volume: 1.4 <= x+y+z < 1.6 brackets the exact Irwin-Hall value', () => {
    const f = new AffineField([1, 1, 1], 0);
    const r = new Region(unitBox(3), [constraint(f, 'slabIn', 1.4, 1.6)]);
    const m = measure(r, { maxBoxes: 300000, minWidth: 1 / 64 });
    note(`certified [${m.lo.toFixed(5)}, ${m.hi.toFixed(5)}], exact = ${SLAB_TRUTH.toFixed(5)}`);
    assert(m.lo <= SLAB_TRUTH && SLAB_TRUTH <= m.hi, 'exact volume outside interval');
  });

  it('an empty region measures to [0,0]', () => {
    const r = new Region(unitBox(3), [
      constraint(axisField(0), 'lt', 0.2),
      constraint(axisField(0), 'ge', 0.8),
    ]);
    const m = measure(r, { minWidth: 1 / 64 });
    assert(m.lo === 0 && m.hi === 0, `expected [0,0], got [${m.lo},${m.hi}]`);
  });

  it('the unconstrained cube measures to exactly [1,1]', () => {
    const m = measure(new Region(unitBox(3)));
    assert(m.lo === 1 && m.hi === 1, `got [${m.lo},${m.hi}]`);
  });
});

describe('11. shared sweep agrees with independent oracle calls', () => {
  it('FieldBoxTree bounds bracket measure() for every threshold', () => {
    const region = new Region(unitBox(3), [constraint(axisField(2), 'lt', 0.8)]);
    const f = new AffineField([0.6, -0.5, 0.3], -0.05);
    const tree = new FieldBoxTree(region, f, { minWidth: 1 / 64, maxBoxes: 200000 });
    const ts = [-0.2, -0.05, 0.0, 0.08, 0.2];
    tree.refine(ts, 20000);
    for (const t of ts) {
      const b = tree.bounds(t);
      const mL = measure(region.with(constraint(f, 'lt', t)), {
        minWidth: 1 / 64,
        maxBoxes: 200000,
      });
      const mR = measure(region.with(constraint(f, 'ge', t)), {
        minWidth: 1 / 64,
        maxBoxes: 200000,
      });
      note(
        `t=${t}: sweep VL=[${b.VL.lo.toFixed(4)},${b.VL.hi.toFixed(4)}] ` +
          `oracle=[${mL.lo.toFixed(4)},${mL.hi.toFixed(4)}]`
      );
      assert(b.VL.lo <= mL.hi + 1e-9 && mL.lo <= b.VL.hi + 1e-9, 'VL intervals disjoint');
      assert(b.VR.lo <= mR.hi + 1e-9 && mR.lo <= b.VR.hi + 1e-9, 'VR intervals disjoint');
      assert(b.VL.lo <= b.VL.hi && b.VR.lo <= b.VR.hi, 'malformed interval');
    }
  });

  it('children measures sum to the parent measure', () => {
    const region = new Region(unitBox(3));
    const f = new AffineField([1, 0.4, -0.7], -0.2);
    const tree = new FieldBoxTree(region, f, { minWidth: 1 / 64 });
    tree.refine([0, 0.1], 20000);
    const P = tree.parentMeasure();
    for (const t of [0, 0.1]) {
      const b = tree.bounds(t);
      assert(b.VL.lo + b.VR.lo <= P.hi + 1e-9, 'lower bounds exceed parent');
      assert(b.VL.hi + b.VR.hi >= P.lo - 1e-9, 'upper bounds below parent');
    }
    note(`parent measure = [${P.lo.toFixed(6)}, ${P.hi.toFixed(6)}] (truth 1)`);
  });

  it('refinement never loosens the sweep bounds', () => {
    const region = new Region(unitBox(3));
    const f = new AffineField([0.9, 0.2, 0.3], -0.6);
    const tree = new FieldBoxTree(region, f, { minWidth: 1 / 128 });
    let prev = null;
    for (let k = 0; k < 4; k++) {
      tree.refine([0], 500);
      const b = tree.bounds(0);
      if (prev) {
        assert(b.VL.lo >= prev.VL.lo - 1e-12, 'VL lower decreased');
        assert(b.VL.hi <= prev.VL.hi + 1e-12, 'VL upper increased');
      }
      prev = b;
    }
    note(`final VL gap = ${(prev.VL.hi - prev.VL.lo).toExponential(2)}`);
  });

  it('slabBounds bracket the exact slab volume and its complement', () => {
    const region = new Region(unitBox(3));
    const f = new AffineField([1, 1, 1], 0);
    const tree = new FieldBoxTree(region, f, { minWidth: 1 / 64, maxBoxes: 200000 });
    tree.refine([1.4, 1.6], 50000);
    const sb = tree.slabBounds(1.4, 1.6);
    note(
      `slab VL=[${sb.VL.lo.toFixed(5)}, ${sb.VL.hi.toFixed(5)}] ` +
        `VR=[${sb.VR.lo.toFixed(5)}, ${sb.VR.hi.toFixed(5)}] exact=${SLAB_TRUTH.toFixed(5)}`
    );
    assert(sb.VL.lo <= SLAB_TRUTH && SLAB_TRUTH <= sb.VL.hi, 'slab outside VL');
    assert(sb.VR.lo <= 1 - SLAB_TRUTH && 1 - SLAB_TRUTH <= sb.VR.hi, 'complement outside VR');
  });
});
