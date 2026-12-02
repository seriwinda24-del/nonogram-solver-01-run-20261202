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
    const mode = small ? 'shortest' : 'shortconf';
    const s = search(p, grid, counter, maxWork, maxNodes, mode);
    if (s.solvedGrid) return s.solvedGrid;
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
