// Core numerics: special functions, heap, RNG, linear algebra, small
// code-length properties not covered by codelength.test.js.

import { describe, it, assert, assertClose, note } from './run.js';
import { makeRng } from '../src/core/rng.js';
import { lgamma, log2Binom, logsumexp2, h2, log2 } from '../src/core/special.js';
import { MaxHeap } from '../src/core/heap.js';
import { symEig, inverseSym, pca } from '../src/core/linalg.js';
import { kt, gainInterval, gainFromVolumes, paramBits } from '../src/core/codelength.js';
import { splitCost } from '../src/core/ledger.js';

describe('core: special functions', () => {
  it('lgamma matches known values (incl. reflection branch)', () => {
    assertClose(lgamma(1), 0, 1e-12, 'lnΓ(1)');
    assertClose(lgamma(2), 0, 1e-12, 'lnΓ(2)');
    assertClose(lgamma(5), Math.log(24), 1e-11, 'lnΓ(5)');
    assertClose(lgamma(0.5), 0.5 * Math.log(Math.PI), 1e-11, 'lnΓ(1/2)');
    assertClose(lgamma(0.25), Math.log(3.6256099082219083), 1e-10, 'lnΓ(1/4)');
    assertClose(lgamma(101), 363.73937555556347, 1e-8, 'lnΓ(101)');
  });

  it('log2Binom, logsumexp2 and h2 behave at edges', () => {
    assertClose(log2Binom(10, 3), log2(120), 1e-10, 'log2 C(10,3)');
    assert(log2Binom(5, 7) === -Infinity, 'C(5,7) should be 0');
    assert(log2Binom(9, 0) === 0 && log2Binom(9, 9) === 0, 'C(n,0)=C(n,n)=1');
    assertClose(logsumexp2(3, 3), 4, 1e-12, 'lse(3,3)');
    assertClose(logsumexp2(-Infinity, 2), 2, 0, 'lse(-inf,2)');
    assertClose(logsumexp2(1000, 1000), 1001, 1e-9, 'lse no overflow');
    assertClose(h2(0.5), 1, 1e-15, 'H2(1/2)');
    assert(h2(0) === 0 && h2(1) === 0, 'H2 endpoints');
  });
});

describe('core: heap and RNG', () => {
  it('MaxHeap pops keys in non-increasing order', () => {
    const rng = makeRng(17);
    const h = new MaxHeap();
    for (let i = 0; i < 500; i++) {
      const k = rng.uniform();
      h.push(k, k);
    }
    let prev = Infinity,
      n = 0;
    while (h.size) {
      const v = h.pop();
      assert(v <= prev, 'heap order violated');
      prev = v;
      n++;
    }
    assert(n === 500 && h.pop() === undefined, 'heap size mismatch');
  });

  it('RNG is deterministic, in range, and normal() has unit moments', () => {
    const a = makeRng(42),
      b = makeRng(42);
    for (let i = 0; i < 100; i++) {
      const u = a.uniform();
      assert(u === b.uniform(), 'same seed diverged');
      assert(u >= 0 && u < 1, 'uniform out of range');
    }
    const r = makeRng(9);
    let s = 0,
      s2 = 0;
    const M = 20000;
    for (let i = 0; i < M; i++) {
      const z = r.normal();
      s += z;
      s2 += z * z;
    }
    const mean = s / M,
      varr = s2 / M - mean * mean;
    note(`normal: mean=${mean.toFixed(4)} var=${varr.toFixed(4)}`);
    assert(Math.abs(mean) < 0.05 && Math.abs(varr - 1) < 0.05, 'normal moments off');
  });

  it('splitIndices is a disjoint cover of 0..n-1', () => {
    const { first, second } = makeRng(3).splitIndices(101, 0.3);
    assert(first.length === 30 && second.length === 71, 'sizes wrong');
    const seen = new Set([...first, ...second]);
    assert(seen.size === 101, 'not a disjoint cover');
    for (let i = 0; i < 101; i++) assert(seen.has(i), `missing ${i}`);
  });
});

describe('core: linear algebra', () => {
  for (const n of [3, 10]) {
    it(`symEig (${n}x${n}): A v = λ v, orthonormal, sorted`, () => {
      const rng = makeRng(100 + n);
      const A = Array.from({ length: n }, () => new Float64Array(n));
      for (let i = 0; i < n; i++) for (let j = i; j < n; j++) A[i][j] = A[j][i] = rng.range(-1, 1);
      const { values, vectors } = symEig(A);
      let worst = 0;
      for (let k = 0; k < n; k++) {
        if (k) assert(values[k] <= values[k - 1] + 1e-12, 'not sorted');
        for (let i = 0; i < n; i++) {
          let s = 0;
          for (let j = 0; j < n; j++) s += A[i][j] * vectors[k][j];
          worst = Math.max(worst, Math.abs(s - values[k] * vectors[k][i]));
        }
        for (let l = 0; l < n; l++) {
          let dot = 0;
          for (let i = 0; i < n; i++) dot += vectors[k][i] * vectors[l][i];
          assert(Math.abs(dot - (k === l ? 1 : 0)) < 1e-8, 'not orthonormal');
        }
      }
      note(`max residual |Av - λv| = ${worst.toExponential(2)}`);
      assert(worst < 1e-5, `residual ${worst}`);
    });
  }

  it('inverseSym gives A A⁻¹ = I for SPD A', () => {
    const rng = makeRng(5);
    const M = [0, 1, 2].map(() => [0, 1, 2].map(() => rng.range(-1, 1)));
    const A = [0, 1, 2].map((i) =>
      [0, 1, 2].map((j) => M.reduce((s, r) => s + r[i] * r[j], 0) + (i === j ? 1 : 0))
    );
    const inv = inverseSym(A);
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++) {
        let s = 0;
        for (let k = 0; k < 3; k++) s += A[i][k] * inv[k][j];
        assert(Math.abs(s - (i === j ? 1 : 0)) < 1e-6, `(AA⁻¹)[${i}][${j}] = ${s}`);
      }
  });

  it('pca recovers the direction of a noisy line', () => {
    const rng = makeRng(8);
    const dir = [0.6, 0.0, 0.8];
    const N = 2000,
      pts = new Float64Array(N * 3),
      idx = [];
    for (let i = 0; i < N; i++) {
      const t = rng.uniform();
      for (let k = 0; k < 3; k++) pts[i * 3 + k] = 0.1 + 0.8 * t * dir[k] + 0.002 * rng.normal();
      idx.push(i);
    }
    const { vectors } = pca(pts, idx);
    const cos = Math.abs(vectors[0][0] * dir[0] + vectors[0][1] * dir[1] + vectors[0][2] * dir[2]);
    note(`|cos| = ${cos.toFixed(6)}`);
    assert(cos > 0.999, 'principal direction off');
  });
});

describe('core: code-length properties', () => {
  it('KT is symmetric and grows with n', () => {
    for (const [a, b] of [
      [3, 7],
      [0, 5],
      [100, 1],
      [40, 40],
    ]) {
      assertClose(kt(a, b), kt(b, a), 1e-10, `KT(${a},${b})`);
    }
    assert(kt(10, 0) < kt(100, 0), 'kt(n,0) should increase with n');
  });

  it('exact volume intervals collapse the gain interval to the point gain', () => {
    const nL = 120,
      nR = 80,
      VL = 0.13,
      VR = 0.61,
      bb = kt(nL, nR),
      c = 7;
    const iv = gainInterval({
      nL,
      nR,
      VL: { lo: VL, hi: VL },
      VR: { lo: VR, hi: VR },
      vEps: 2 ** -30,
      branchBits: bb,
      cSplit: c,
    });
    const g = gainFromVolumes({ nL, nR, VL, VR, branchBits: bb, cSplit: c });
    assertClose(iv.lo, g, 1e-9, 'G- = G');
    assertClose(iv.hi, g, 1e-9, 'G+ = G');
    assert(iv.kind === 'certified', 'provenance should default to certified');
  });

  it('probabilistic provenance propagates into the gain interval', () => {
    const iv = gainInterval({
      nL: 5,
      nR: 5,
      VL: { lo: 0.1, hi: 0.2, kind: 'probabilistic' },
      VR: { lo: 0.5, hi: 0.6, kind: 'certified' },
      vEps: 2 ** -30,
      branchBits: kt(5, 5),
    });
    assert(iv.kind === 'probabilistic', 'provenance lost');
  });

  it('protocols differ by exactly the parameter bits; slabs cost more', () => {
    const base = { paramCount: 4, n: 1000, numFamilies: 3, numThresholds: 24 };
    const full = splitCost({ ...base, protocol: 'fullSample' });
    const cond = splitCost({ ...base, protocol: 'conditional' });
    assertClose(full - cond, paramBits(1000, 4), 1e-12, 'param bits');
    assert(splitCost({ ...base, slab: true }) > splitCost(base), 'slab should cost more');
  });
});
