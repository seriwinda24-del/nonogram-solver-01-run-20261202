// Nyx Nonogram Solver — nonogram-solver-01-run-20261202.
// One program answers 10 nonogram puzzles in a single run, deterministically.
// Method: exact line solving by counting DP (forward/backward placement counts,
// which also give per-cell marginals), propagation to a fixed point, single-cell
// probing, then depth-first search with marginal-guided branching. All budgets
// are counted in work (line solves / search nodes), never wall-clock time, so
// two runs write byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Line solver: exact placement counting by DP.
// solveLineCounts(line, L, clue) -> { feasible, total, filled, empty }
//   total = number of placements of the clue consistent with the line.
//   filled[c] / empty[c] = number of those placements with cell c filled / empty.
// Consensus: filled[c] == 0 -> EMPTY; empty[c] == 0 -> FILLED.
// Counts are exact integers (Float64 is exact below 2^53; line placement counts
// here stay far below that). Scratch buffers are reused; results are copied out
// into the module-level out arrays, which callers must consume immediately.
// ---------------------------------------------------------------------------
const MAXL = 80;
const MAXK = 40;
const fwd = new Float64Array((MAXK + 1) * (MAXL + 1));
const bwd = new Float64Array((MAXK + 1) * (MAXL + 2));
const noEmptyPref = new Int32Array(MAXL + 1);
const noFilledPref = new Int32Array(MAXL + 1);
const outFilled = new Float64Array(MAXL);
const outEmpty = new Float64Array(MAXL);
const diffScratch = new Float64Array(MAXL + 1);

function solveLineCounts(line, L, clue) {
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  noEmptyPref[0] = 0;
  noFilledPref[0] = 0;
  for (let i = 0; i < L; i++) {
    noEmptyPref[i + 1] = noEmptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    noFilledPref[i + 1] = noFilledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => noEmptyPref[b] - noEmptyPref[a] === 0;
  const noFilled = (a, b) => noFilledPref[b] - noFilledPref[a] === 0;
  // fwd[j*(L+1)+i]: ways to place the first j blocks inside [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 0; i <= L; i++) {
      let v = 0;
      if (i > 0 && line[i - 1] !== FILLED) v += fwd[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[prev + s - 1];
      }
      fwd[base + i] = v;
    }
  }
  const total = fwd[k * W1 + L];
  if (total === 0) return { feasible: false, total: 0, filled: outFilled, empty: outEmpty };
  // bwd[j*(L+2)+i]: ways to place blocks j..k-1 inside [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED) v += bwd[base + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += bwd[k * W2 + e];
        else if (e < L && line[e] !== FILLED) v += bwd[next + e + 1];
      }
      bwd[base + i] = v;
    }
  }
  // empty[c]: placements with cell c empty = sum over splits j.
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      outEmpty[c] = 0;
      continue;
    }
    let e = 0;
    for (let j = 0; j <= k; j++) e += fwd[j * W1 + c] * bwd[j * W2 + c + 1];
    outEmpty[c] = e;
  }
  // filled[c]: for each block j starting at s, left*right placements fill [s, s+len).
  const diff = diffScratch;
  for (let i = 0; i <= L; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const e2 = s + len;
      let left;
      let right;
      if (j === 0) left = fwd[s];
      else {
        if (s < 1 || line[s - 1] === FILLED) continue;
        left = fwd[j * W1 + s - 1];
      }
      if (j === k - 1) right = bwd[k * W2 + e2];
      else {
        if (e2 >= L || line[e2] === FILLED) continue;
        right = bwd[(j + 1) * W2 + e2 + 1];
      }
      const v = left * right;
      if (v !== 0) {
        diff[s] += v;
        diff[e2] -= v;
      }
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    outFilled[c] = run;
  }
  return { feasible: true, total, filled: outFilled, empty: outEmpty };
}

// ---------------------------------------------------------------------------
// Puzzle + propagation
// ---------------------------------------------------------------------------
const rowBuf = new Int8Array(MAXL);
const colBuf = new Int8Array(MAXL);

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

function clueOfLine(cells) {
  const out = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p, grid) {
  const { W, H } = p;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(clueOfLine(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(clueOfLine(col), p.cols[x])) return false;
  }
  return true;
}

// Line-consensus propagation to a fixed point. counter.n counts line solves;
// aborts with 'budget' once it passes maxWork. grid is modified in place.
function propagate(p, grid, counter, maxWork, dRows = null, dCols = null) {
  const { W, H } = p;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  if (dRows === null) rowDirty.fill(1);
  else for (const y of dRows) rowDirty[y] = 1;
  if (dCols === null) colDirty.fill(1);
  else for (const x of dCols) colDirty[x] = 1;
  for (;;) {
    let more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++counter.n > maxWork) return { status: 'budget' };
      const r = solveLineCounts(rowBuf, W, p.rows[y]);
      if (!r.feasible) return { status: 'contradiction' };
      for (let x = 0; x < W; x++) {
        let v = rowBuf[x];
        if (v === UNKNOWN) {
          if (r.empty[x] === 0 && r.filled[x] > 0) v = FILLED;
          else if (r.filled[x] === 0 && r.empty[x] > 0) v = EMPTY;
        }
        if (v !== rowBuf[x]) {
          grid[y * W + x] = v;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (++counter.n > maxWork) return { status: 'budget' };
      const r = solveLineCounts(colBuf, H, p.cols[x]);
      if (!r.feasible) return { status: 'contradiction' };
      for (let y = 0; y < H; y++) {
        let v = colBuf[y];
        if (v === UNKNOWN) {
          if (r.empty[y] === 0 && r.filled[y] > 0) v = FILLED;
          else if (r.filled[y] === 0 && r.empty[y] > 0) v = EMPTY;
        }
        if (v !== colBuf[y]) {
          grid[y * W + x] = v;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
    if (!more) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck' };
  return { status: verify(p, grid) ? 'solved' : 'contradiction' };
}

// Single-cell probing: try each unknown cell both ways; a value that
// contradicts is ruled out, cells both trials agree on are set. Bounded by work.
function probe(p, grid, counter, maxWork) {
  let r = propagate(p, grid, counter, maxWork);
  if (r.status !== 'stuck') return r;
  for (;;) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (counter.n > maxWork) return { status: 'budget' };
      const cy = Math.floor(cell / p.W);
      const cx = cell % p.W;
      const gA = grid.slice();
      gA[cell] = FILLED;
      const rA = propagate(p, gA, counter, maxWork, [cy], [cx]);
      if (rA.status === 'solved') {
        grid.set(gA);
        return { status: 'solved' };
      }
      if (counter.n > maxWork) return { status: 'budget' };
      const gB = grid.slice();
      gB[cell] = EMPTY;
      const rB = propagate(p, gB, counter, maxWork, [cy], [cx]);
      if (rB.status === 'solved' && rA.status === 'contradiction') {
        grid.set(gB);
        return { status: 'solved' };
      }
      if (counter.n > maxWork) return { status: 'budget' };
      if (rA.status === 'contradiction' && rB.status === 'contradiction') return { status: 'contradiction' };
      if (rA.status === 'contradiction') {
        grid.set(gB);
        moved = true;
      } else if (rB.status === 'contradiction') {
        grid.set(gA);
        moved = true;
      } else {
        let changed = false;
        const dRows = [];
        const dCols = [];
        const seenR = new Set();
        const seenC = new Set();
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
            grid[i] = gA[i];
            changed = true;
            const ry = Math.floor(i / p.W);
            const rx = i % p.W;
            if (!seenR.has(ry)) {
              seenR.add(ry);
              dRows.push(ry);
            }
            if (!seenC.has(rx)) {
              seenC.add(rx);
              dCols.push(rx);
            }
          }
        }
        if (changed) {
          moved = true;
          const rr = propagate(p, grid, counter, maxWork, dRows, dCols);
          if (rr.status !== 'stuck') return rr;
        }
      }
    }
    if (!moved) break;
  }
  return { status: 'stuck' };
}

// ---------------------------------------------------------------------------
// Branching
// ---------------------------------------------------------------------------
// 'shortest': first unknown cell of the line with the fewest unknowns.
// 'shortconf': within the line with the fewest unknowns, the cell whose
//   marginal is most extreme; value order by the combined row+column marginal.
function pickBranch(p, grid, mode) {
  const { W, H } = p;
  if (mode === 'shortest') {
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best < 0 ? null : { cell: best, tryFilledFirst: true };
  }
  // shortconf
  let bestLine = -1;
  let bestIsRow = true;
  let bestUnk = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < bestUnk) {
      bestUnk = n;
      bestLine = y;
      bestIsRow = true;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < bestUnk) {
      bestUnk = n;
      bestLine = x;
      bestIsRow = false;
    }
  }
  if (bestLine < 0) return null;
  let cell = -1;
  let bestScore = -1;
  let pLine = 0.5;
  if (bestIsRow) {
    const y = bestLine;
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
    const r = solveLineCounts(rowBuf, W, p.rows[y]);
    if (!r.feasible) return { contradiction: true };
    for (let x = 0; x < W; x++) {
      if (rowBuf[x] !== UNKNOWN) continue;
      const pf = r.filled[x] / r.total;
      const s = Math.abs(pf - 0.5);
      if (s > bestScore) {
        bestScore = s;
        cell = y * W + x;
        pLine = pf;
      }
    }
    const cx = cell % W;
    for (let yy = 0; yy < H; yy++) colBuf[yy] = grid[yy * W + cx];
    const rc = solveLineCounts(colBuf, H, p.cols[cx]);
    const pCol = rc.filled[Math.floor(cell / W)] / rc.total;
    return { cell, tryFilledFirst: (pLine + pCol) / 2 >= 0.5 };
  }
  const x = bestLine;
  for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
  const r = solveLineCounts(colBuf, H, p.cols[x]);
  if (!r.feasible) return { contradiction: true };
  for (let y = 0; y < H; y++) {
    if (colBuf[y] !== UNKNOWN) continue;
    const pf = r.filled[y] / r.total;
    const s = Math.abs(pf - 0.5);
    if (s > bestScore) {
      bestScore = s;
      cell = y * W + x;
      pLine = pf;
    }
  }
  const ry = Math.floor(cell / W);
  for (let xx = 0; xx < W; xx++) rowBuf[xx] = grid[ry * W + xx];
  const rc = solveLineCounts(rowBuf, W, p.rows[ry]);
  const pRow = rc.filled[cell % W] / rc.total;
  return { cell, tryFilledFirst: (pLine + pRow) / 2 >= 0.5 };
}

// Iterative depth-first search (explicit stack; recursion depth can be in the
// thousands). Bounded by work (line solves) and node count. Deterministic.
function search(p, startGrid, counter, maxWork, maxNodes, mode) {
  let nodes = 0;
  let solvedGrid = null;
  const stack = [{ grid: startGrid.slice(), cell: -1, order: null, next: 0, entered: false, byRow: -1, byCol: -1 }];
  while (stack.length > 0) {
    if (solvedGrid || counter.n > maxWork || nodes >= maxNodes) break;
    const f = stack[stack.length - 1];
    if (f.entered === false) {
      f.entered = true;
      nodes++;
      const r = f.byRow < 0
        ? propagate(p, f.grid, counter, maxWork)
        : propagate(p, f.grid, counter, maxWork, [f.byRow], [f.byCol]);
      if (r.status === 'contradiction' || r.status === 'budget') {
        stack.pop();
        continue;
      }
      if (r.status === 'solved') {
        solvedGrid = f.grid;
        break;
      }
      const b = pickBranch(p, f.grid, mode);
      if (!b || b.contradiction) {
        stack.pop();
        continue;
      }
      f.cell = b.cell;
      f.order = b.tryFilledFirst ? [FILLED, EMPTY] : [EMPTY, FILLED];
      f.next = 0;
    }
    if (f.next < f.order.length) {
      const v = f.order[f.next++];
      const g2 = f.grid.slice();
      g2[f.cell] = v;
      stack.push({ grid: g2, cell: -1, order: null, next: 0, entered: false, byRow: Math.floor(f.cell / p.W), byCol: f.cell % p.W });
    } else {
      stack.pop();
    }
  }
  return { solvedGrid, nodes };
}

// Best-effort fallback: fill remaining unknowns by combined row+column marginal.
function fillFallback(p, grid) {
  const { W, H } = p;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
    const r = solveLineCounts(rowBuf, W, p.rows[y]);
    if (!r.feasible) continue;
    for (let x = 0; x < W; x++) {
      if (rowBuf[x] !== UNKNOWN) continue;
      grid[y * W + x] = r.filled[x] / r.total >= 0.5 ? FILLED : EMPTY;
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
}

// ---------------------------------------------------------------------------
// v3: Divide-and-Concur / RRR (relaxed-reflect-reflect, Elser) + exact finish.
// Binary projections via exact min-cost line DP; BP beliefs as init.
// Verified on practice set: beta=0.1 solves i007 (1238 it), t00 (328 it);
// beta=0.05 solves i008 (1785 it); t03 stalls at disagree=2 then the exact
// finish (coordinate descent) closes it in 2 repairs. t01/i009/i010 resist
// RRR (spurious fixed points, Hamming ~1200) — see NOTES-v3.md.
// ---------------------------------------------------------------------------
const wFwd = new Float64Array((MAXK + 1) * (MAXL + 1));
const wBwd = new Float64Array((MAXK + 1) * (MAXL + 2));
const wOut = new Float64Array(MAXL);
const wDiff = new Float64Array(MAXL + 1);
const wFBuf = new Float64Array(MAXL);
const wEBuf = new Float64Array(MAXL);

function solveLineWeighted(L, clue, wF, wE) {
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) wFwd[i] = i === 0 ? 1 : wFwd[i - 1] * wE[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 0; i <= L; i++) {
      let v = 0;
      if (i > 0) v += wFwd[base + i - 1] * wE[i - 1];
      const s = i - len;
      if (s >= 0) {
        let bp = 1;
        for (let c = s; c < i; c++) bp *= wF[c];
        if (bp !== 0) {
          if (j === 1) v += wFwd[s] * bp;
          else if (s >= 1) v += wFwd[prev + s - 1] * wE[s - 1] * bp;
        }
      }
      wFwd[base + i] = v;
    }
  }
  const totalRaw = wFwd[k * W1 + L];
  if (totalRaw === 0) return { feasible: false, total: 0, p: wOut };
  let M = 0;
  for (let j = 0; j <= k; j++) for (let i = 0; i <= L; i++) if (wFwd[j * W1 + i] > M) M = wFwd[j * W1 + i];
  for (let i = L; i >= 0; i--) wBwd[k * W2 + i] = i === L ? 1 : wBwd[k * W2 + i + 1] * wE[i];
  for (let j = 0; j < k; j++) wBwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = wBwd[base + i + 1] * wE[i];
      const e = i + len;
      if (e <= L) {
        let bp = 1;
        for (let c = i; c < e; c++) bp *= wF[c];
        if (bp !== 0) {
          if (j === k - 1) v += bp * wBwd[k * W2 + e];
          else if (e < L) v += bp * wE[e] * wBwd[next + e + 1];
        }
      }
      wBwd[base + i] = v;
    }
  }
  let N = 0;
  for (let j = 0; j <= k; j++) for (let i = 0; i <= L; i++) if (wBwd[j * W2 + i] > N) N = wBwd[j * W2 + i];
  for (let j = 0; j <= k; j++) for (let i = 0; i <= L; i++) wFwd[j * W1 + i] /= M;
  for (let j = 0; j <= k; j++) for (let i = 0; i <= L; i++) wBwd[j * W2 + i] /= N;
  for (let i = 0; i <= L; i++) wDiff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      let bp = 1;
      for (let c = s; c < s + len; c++) bp *= wF[c];
      if (bp === 0) continue;
      const e2 = s + len;
      let left;
      let right;
      if (j === 0) left = wFwd[s];
      else {
        if (s < 1) continue;
        left = wFwd[j * W1 + s - 1] * wE[s - 1];
      }
      if (j === k - 1) right = wBwd[k * W2 + e2];
      else {
        if (e2 >= L) continue;
        right = wE[e2] * wBwd[(j + 1) * W2 + e2 + 1];
      }
      const v = left * bp * right;
      if (v !== 0) {
        wDiff[s] += v;
        wDiff[e2] -= v;
      }
    }
  }
  const totalS = wFwd[k * W1 + L];
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += wDiff[c];
    let pp = (N * run) / totalS;
    if (pp < 0) pp = 0;
    if (pp > 1) pp = 1;
    wOut[c] = pp;
  }
  return { feasible: true, total: totalRaw, p: wOut };
}

const BP_CLAMP_LO = 1e-4;
const BP_CLAMP_HI = 1 - 1e-4;
const clampMsg = (v) => (v < BP_CLAMP_LO ? BP_CLAMP_LO : v > BP_CLAMP_HI ? BP_CLAMP_HI : v);

function bpIterate(p, grid, msgR, msgC, newR, newC, counter, maxWork) {
  const { W, H } = p;
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) {
      const g = grid[y * W + x];
      if (g === UNKNOWN) {
        unk++;
        wFBuf[x] = clampMsg(msgC[y * W + x]);
        wEBuf[x] = 1 - wFBuf[x];
      } else if (g === FILLED) {
        wFBuf[x] = 1;
        wEBuf[x] = 0;
      } else {
        wFBuf[x] = 0;
        wEBuf[x] = 1;
      }
    }
    if (unk === 0) {
      for (let x = 0; x < W; x++) newR[y * W + x] = grid[y * W + x] === FILLED ? 1 : 0;
      continue;
    }
    if (++counter.n > maxWork) return false;
    const r = solveLineWeighted(W, p.rows[y], wFBuf, wEBuf);
    if (!r.feasible) return 'contradiction';
    for (let x = 0; x < W; x++) newR[y * W + x] = r.p[x];
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) {
      const g = grid[y * W + x];
      if (g === UNKNOWN) {
        unk++;
        wFBuf[y] = clampMsg(msgR[y * W + x]);
        wEBuf[y] = 1 - wFBuf[y];
      } else if (g === FILLED) {
        wFBuf[y] = 1;
        wEBuf[y] = 0;
      } else {
        wFBuf[y] = 0;
        wEBuf[y] = 1;
      }
    }
    if (unk === 0) {
      for (let y = 0; y < H; y++) newC[y * W + x] = grid[y * W + x] === FILLED ? 1 : 0;
      continue;
    }
    if (++counter.n > maxWork) return false;
    const r = solveLineWeighted(H, p.cols[x], wFBuf, wEBuf);
    if (!r.feasible) return 'contradiction';
    for (let y = 0; y < H; y++) newC[y * W + x] = r.p[y];
  }
  return true;
}

function bpRun(p, grid, msgR, msgC, belief, counter, maxWork, iters, damp, tol) {
  const { W, H } = p;
  const cells = W * H;
  const newR = new Float64Array(cells);
  const newC = new Float64Array(cells);
  let maxDelta = Infinity;
  let it = 0;
  for (; it < iters; it++) {
    const r = bpIterate(p, grid, msgR, msgC, newR, newC, counter, maxWork);
    if (r === 'contradiction') return { ok: false, reason: 'contradiction', iters: it, maxDelta };
    if (r === false) return { ok: false, reason: 'budget', iters: it, maxDelta };
    maxDelta = 0;
    for (let i = 0; i < cells; i++) {
      const nr = damp * msgR[i] + (1 - damp) * newR[i];
      const nc = damp * msgC[i] + (1 - damp) * newC[i];
      const dR = Math.abs(nr - msgR[i]);
      const dC = Math.abs(nc - msgC[i]);
      if (dR > maxDelta) maxDelta = dR;
      if (dC > maxDelta) maxDelta = dC;
      msgR[i] = nr;
      msgC[i] = nc;
    }
    if (maxDelta < tol) break;
  }
  for (let i = 0; i < cells; i++) {
    if (grid[i] !== UNKNOWN) {
      belief[i] = grid[i] === FILLED ? 1 : 0;
      continue;
    }
    const a = clampMsg(msgR[i]);
    const b = clampMsg(msgC[i]);
    const num = a * b;
    const den = num + (1 - a) * (1 - b);
    belief[i] = den === 0 ? 0.5 : num / den;
  }
  return { ok: true, iters: it + 1, maxDelta };
}

// ---- exact min-cost placement (float costs), reusable scratch ----
const _prefE = new Float64Array(MAXL + 1);
const _prefF = new Float64Array(MAXL + 1);
const _dps = [];
const _chs = [];
for (let b = 0; b <= MAXK; b++) { _dps.push(new Float64Array(MAXL + 1)); _chs.push(new Int8Array(MAXL + 1)); }

function bestPlacementCost(clue, costF, costE) {
  const L = costF.length;
  const k = clue.length;
  const INF = 1e18;
  for (let i = 0; i < L; i++) { _prefE[i + 1] = _prefE[i] + costE[i]; _prefF[i + 1] = _prefF[i] + costF[i]; }
  const dp0 = _dps[0];
  for (let i = 0; i <= L; i++) dp0[i] = _prefE[i];
  for (let b = 1; b <= k; b++) {
    const len = clue[b - 1];
    const dp = _dps[b], ch = _chs[b], prev = _dps[b - 1];
    dp[0] = INF;
    for (let i = 1; i <= L; i++) {
      let best = dp[i - 1] + costE[i - 1];
      let c = 0;
      if (i >= len) {
        const blockCost = _prefF[i] - _prefF[i - len];
        let pv;
        if (b === 1) pv = _prefE[i - len];
        else pv = i - len - 1 < 0 ? INF : prev[i - len - 1] + costE[i - len - 1];
        if (pv < INF && pv + blockCost < best) { best = pv + blockCost; c = 1; }
      }
      dp[i] = best; ch[i] = c;
    }
  }
  const out = new Int8Array(L).fill(EMPTY);
  let i = L;
  for (let b = k; b >= 1; b--) {
    while (i > 0 && _chs[b][i] === 0) i--;
    const len = clue[b - 1];
    for (let j = i - len; j < i; j++) out[j] = FILLED;
    i = i - len - 1;
  }
  return out;
}

// Min-flip distance of a binary line to the clue.
function lineDistance(vals, clue) {
  const L = vals.length, k = clue.length, INF = 1e9;
  const costE = new Float64Array(L), costF = new Float64Array(L);
  for (let i = 0; i < L; i++) { costE[i] = vals[i] === FILLED ? 1 : 0; costF[i] = vals[i] === EMPTY ? 1 : 0; }
  const pE = new Float64Array(L + 1), pF = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) { pE[i + 1] = pE[i] + costE[i]; pF[i + 1] = pF[i] + costF[i]; }
  let dp = new Float64Array(L + 1), ndp = new Float64Array(L + 1);
  for (let i = 0; i <= L; i++) dp[i] = pE[i];
  for (let b = 1; b <= k; b++) {
    const len = clue[b - 1];
    ndp[0] = INF;
    for (let i = 1; i <= L; i++) {
      let best = ndp[i - 1] + costE[i - 1];
      if (i >= len) {
        const bc = pF[i] - pF[i - len];
        let pv;
        if (b === 1) pv = pE[i - len];
        else pv = i - len - 1 < 0 ? INF : dp[i - len - 1] + costE[i - len - 1];
        if (pv < INF) best = Math.min(best, pv + bc);
      }
      ndp[i] = best;
    }
    const tmp = dp; dp = ndp; ndp = tmp;
  }
  return dp[L];
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// One RRR attempt. Returns { solvedGrid, bestGrid01, bestDis }.
// Deterministic: fixed iteration count, seeded RNG only.
function solveRRR(p, grid, counter, maxIter, beta, initMode, seed) {
  const { W, H } = p;
  const N = W * H;
  const rng = mulberry32(seed);
  const x = new Float64Array(N);
  const pinned = new Uint8Array(N);
  for (let i = 0; i < N; i++) if (grid[i] !== UNKNOWN) pinned[i] = 1;
  if (initMode === 'bp') {
    const msgR = new Float64Array(N).fill(0.5);
    const msgC = new Float64Array(N).fill(0.5);
    const belief = new Float64Array(N);
    bpRun(p, grid, msgR, msgC, belief, counter, 1000000, 8, 0.5, 2e-3);
    for (let i = 0; i < N; i++) x[i] = grid[i] === UNKNOWN ? belief[i] : (grid[i] === FILLED ? 1 : 0);
  } else if (initMode === 'rand') {
    for (let i = 0; i < N; i++) x[i] = grid[i] === UNKNOWN ? rng() : (grid[i] === FILLED ? 1 : 0);
  } else {
    for (let i = 0; i < N; i++) x[i] = grid[i] === UNKNOWN ? 0.5 : (grid[i] === FILLED ? 1 : 0);
  }
  const xA = new Int8Array(N);
  const xB = new Int8Array(N);
  const xR = new Float64Array(N);
  const cF = new Float64Array(Math.max(W, H));
  const cE = new Float64Array(Math.max(W, H));
  let bestDis = Infinity;
  let bestGrid01 = null;
  for (let it = 0; it < maxIter; it++) {
    for (let y = 0; y < H; y++) {
      for (let xx = 0; xx < W; xx++) { const v = x[y * W + xx]; cF[xx] = (1 - v) * (1 - v); cE[xx] = v * v; }
      const pl = bestPlacementCost(p.rows[y], cF.subarray(0, W), cE.subarray(0, W));
      for (let xx = 0; xx < W; xx++) xA[y * W + xx] = pl[xx] === FILLED ? 1 : 0;
    }
    for (let i = 0; i < N; i++) xR[i] = 2 * xA[i] - x[i];
    for (let xx = 0; xx < W; xx++) {
      for (let yy = 0; yy < H; yy++) { const v = xR[yy * W + xx]; cF[yy] = (1 - v) * (1 - v); cE[yy] = v * v; }
      const pl = bestPlacementCost(p.cols[xx], cF.subarray(0, H), cE.subarray(0, H));
      for (let yy = 0; yy < H; yy++) xB[yy * W + xx] = pl[yy] === FILLED ? 1 : 0;
    }
    let dis = 0;
    for (let i = 0; i < N; i++) if (xA[i] !== xB[i]) dis++;
    if (dis < bestDis) { bestDis = dis; bestGrid01 = xA.slice(); }
    if (dis === 0) {
      const g = new Int8Array(N);
      for (let i = 0; i < N; i++) g[i] = xA[i] === 1 ? FILLED : EMPTY;
      return { solvedGrid: g, bestGrid01: xA.slice(), bestDis: 0 };
    }
    for (let i = 0; i < N; i++) {
      if (pinned[i]) continue;
      x[i] += beta * (xB[i] - xA[i]);
    }
  }
  return { solvedGrid: null, bestGrid01, bestDis };
}

// Exact finish: coordinate descent from a near-solution 0/1 grid.
// Returns a solved grid, or null. Deterministic (seeded RNG).
function finishFrom(p, grid01, seed, maxRepairs) {
  const { W, H } = p;
  const N = W * H;
  const g = new Int8Array(N);
  for (let i = 0; i < N; i++) g[i] = grid01[i] === 1 ? FILLED : EMPTY;
  const rowDist = new Int32Array(H);
  const colDist = new Int32Array(W);
  const colVals = new Int8Array(H);
  const rowVals = new Int8Array(W);
  const cfR = new Float64Array(W), ceR = new Float64Array(W);
  const cfC = new Float64Array(H), ceC = new Float64Array(H);
  function computeAllF() {
    let F = 0;
    for (let y = 0; y < H; y++) { rowDist[y] = lineDistance(g.subarray(y * W, (y + 1) * W), p.rows[y]); F += rowDist[y]; }
    for (let xx = 0; xx < W; xx++) {
      for (let yy = 0; yy < H; yy++) colVals[yy] = g[yy * W + xx];
      colDist[xx] = lineDistance(colVals, p.cols[xx]); F += colDist[xx];
    }
    return F;
  }
  function repairRowF(y) {
    const oldRowD = rowDist[y];
    for (let xx = 0; xx < W; xx++) {
      for (let yy = 0; yy < H; yy++) colVals[yy] = g[yy * W + xx];
      const cur = g[y * W + xx];
      colVals[y] = cur === FILLED ? EMPTY : FILLED;
      const dFlip = lineDistance(colVals, p.cols[xx]);
      cfR[xx] = cur === FILLED ? colDist[xx] : dFlip;
      ceR[xx] = cur === EMPTY ? colDist[xx] : dFlip;
    }
    const place = bestPlacementCost(p.rows[y], cfR, ceR);
    let delta = -oldRowD, changed = 0;
    for (let xx = 0; xx < W; xx++) {
      if ((place[xx] === FILLED ? 1 : 0) !== (g[y * W + xx] === FILLED ? 1 : 0)) {
        const nv = place[xx] === FILLED ? cfR[xx] : ceR[xx];
        delta += nv - colDist[xx];
        colDist[xx] = nv;
        g[y * W + xx] = place[xx];
        changed++;
      }
    }
    rowDist[y] = 0;
    return { delta, changed };
  }
  function repairColF(xx) {
    const oldColD = colDist[xx];
    for (let yy = 0; yy < H; yy++) {
      for (let x2 = 0; x2 < W; x2++) rowVals[x2] = g[yy * W + x2];
      const cur = g[yy * W + xx];
      rowVals[xx] = cur === FILLED ? EMPTY : FILLED;
      const dFlip = lineDistance(rowVals, p.rows[yy]);
      cfC[yy] = cur === FILLED ? rowDist[yy] : dFlip;
      ceC[yy] = cur === EMPTY ? rowDist[yy] : dFlip;
    }
    const place = bestPlacementCost(p.cols[xx], cfC, ceC);
    let delta = -oldColD, changed = 0;
    for (let yy = 0; yy < H; yy++) {
      if ((place[yy] === FILLED ? 1 : 0) !== (g[yy * W + xx] === FILLED ? 1 : 0)) {
        const nv = place[yy] === FILLED ? cfC[yy] : ceC[yy];
        delta += nv - rowDist[yy];
        rowDist[yy] = nv;
        g[yy * W + xx] = place[yy];
        changed++;
      }
    }
    colDist[xx] = 0;
    return { delta, changed };
  }
  let F = computeAllF();
  const fRng = mulberry32(seed);
  let reps = 0;
  while (F > 0 && reps < maxRepairs) {
    reps++;
    const badRows = [], badCols = [];
    for (let y = 0; y < H; y++) if (rowDist[y] > 0) badRows.push(y);
    for (let xx = 0; xx < W; xx++) if (colDist[xx] > 0) badCols.push(xx);
    if (badRows.length === 0 && badCols.length === 0) break;
    const isRow = badRows.length > 0 && (badCols.length === 0 || fRng() < 0.5);
    const r = isRow ? repairRowF(badRows[Math.floor(fRng() * badRows.length)])
      : repairColF(badCols[Math.floor(fRng() * badCols.length)]);
    if (r.changed === 0) break;
    F += r.delta;
    if (F < 0) F = computeAllF();
  }
  F = computeAllF();
  if (F === 0 && verify(p, g)) return g;
  return null;
}

// Big-puzzle driver: RRR attempts in sequence, then exact finish on the
// best near-solution grid. Deterministic work budgets (iteration counts).
function solveBig(p, grid, counter) {
  const attempts = [
    { beta: 0.05, init: 'bp', seed: 1, iters: 2000 },
    { beta: 0.1, init: 'bp', seed: 1, iters: 1500 },
  ];
  let bestGrid01 = null;
  let bestDis = Infinity;
  for (const a of attempts) {
    const r = solveRRR(p, grid, counter, a.iters, a.beta, a.init, a.seed);
    if (r.solvedGrid) return r.solvedGrid;
    if (r.bestDis < bestDis) { bestDis = r.bestDis; bestGrid01 = r.bestGrid01; }
  }
  if (bestGrid01 && bestDis <= 60) {
    const f = finishFrom(p, bestGrid01, 777, 2000);
    if (f) return f;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Per-puzzle driver with deterministic budgets (work counts only).
// ---------------------------------------------------------------------------
function solvePuzzle(p) {
  const cells = p.W * p.H;
  const small = cells <= 2500;
  const counter = { n: 0 };
  const maxWork = small ? 400000 : 30000;
  const maxNodes = small ? 100000 : 4000;
  const grid = new Int8Array(cells);
  let r = propagate(p, grid, counter, maxWork);
  if (r.status === 'solved') return grid;
  if (r.status === 'stuck' && small) {
    r = probe(p, grid, counter, maxWork);
    if (r.status === 'solved') return grid;
  }
  if (r.status === 'stuck' || r.status === 'budget') {
    if (!small) {
      const big = solveBig(p, grid, counter);
      if (big) return big;
    } else {
      const s = search(p, grid, counter, maxWork, maxNodes, 'shortest');
      if (s.solvedGrid) return s.solvedGrid;
    }
  }
  fillFallback(p, grid);
  return grid;
}

// ---------------------------------------------------------------------------
// Main: read every instance under /input, write /output/<id>/solution.txt.
// ---------------------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const p = readPuzzle(text);
  const grid = solvePuzzle(p);
  const lines = [];
  for (let y = 0; y < p.H; y++) {
    let row = '';
    for (let x = 0; x < p.W; x++) row += grid[y * p.W + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
