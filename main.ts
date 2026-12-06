// rubiks-cube-solver-01 entry: Kociemba two-phase (cubejs 1.3.2, MIT — see LICENSE and
// NOTICE; cube.mjs / twophase.mjs are the kit baseline's modules, unchanged) with two
// improvements over the house baseline (which stops at its first solution of at most
// 22 moves):
//
//   1. Fixed node budget, keep the shortest: each cube is searched with a fixed number
//      of search nodes (never the clock, so two runs write identical bytes) and the
//      shortest solution found within the budget wins.
//   2. Three phase-1 axes: the two-phase subgroup <U,D,R2,F2,L2,B2> depends on which
//      axis is U/D. A cube that needs 10+ moves to reach the subgroup on the U/D axis
//      may need far fewer on the R/L or F/B axis. So each cube is solved in three
//      whole-cube rotations (identity, 90 deg about the F-B axis, 90 deg about the
//      R-L axis) and the shortest verified solution of the three is kept. Rotating is
//      done on the facelet string (position + outward normal per facelet), then the
//      letters are relabelled so the centres are canonical again (fromFacelets
//      requires each face centre to be its own letter); solution moves are mapped back
//      through the inverse rotation and verified on the original cube before use.
//
// Budget: 10,000,000 nodes per axis per cube (30 solves of 10 cubes). On one CPU that
// is about 18 s including table setup, well inside the 60 s wall for the whole set.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Cube, moveName, parseMoves } from './cube.mjs';
import { initTables, solve } from './twophase.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
/** Search nodes spent per axis per cube. Fixed work, never the clock. */
const NODES_PER_AXIS = 10000000;
/** Longest solution the search may return. */
const MAX_LENGTH = 22;

// ---------------------------------------------------------------- whole-cube rotations
// Facelet coordinates: face f (0=U, 1=R, 2=F, 3=D, 4=L, 5=B), n 1..9 row-major as the
// face is seen from outside (U up for the side faces, F at the bottom of U's picture
// and at the top of D's). Each facelet is a cubie position plus its outward normal.
function coords(f, n) {
  const row = ((n - 1) / 3) | 0, col = (n - 1) % 3;
  switch (f) {
    case 0: return [col - 1, 1 - row, 1];
    case 1: return [1, col - 1, 1 - row];
    case 2: return [col - 1, -1, 1 - row];
    case 3: return [col - 1, row - 1, -1];
    case 4: return [-1, 1 - col, 1 - row];
    default: return [1 - col, 1, 1 - row];
  }
}
const FACES = 'URFDLB';
const NORMALS = [[0, 0, 1], [1, 0, 0], [0, -1, 0], [0, 0, -1], [-1, 0, 0], [0, 1, 0]];
const key = (v) => v.join(',');
const POSNORM2IDX = new Map();
for (let f = 0; f < 6; f++) {
  for (let n = 1; n <= 9; n++) {
    POSNORM2IDX.set(key(coords(f, n)) + '|' + key(NORMALS[f]), 9 * f + n - 1);
  }
}
const FACE_AT = new Map(NORMALS.map((n, i) => [key(n), i]));

/** The three rotations: identity (U/D axis), 90 deg about the F-B axis (R/L axis on top), 90 deg about the R-L axis (F/B axis on top). */
const ROTS = [
  { fwd: (x, y, z) => [x, y, z], inv: (x, y, z) => [x, y, z] },
  { fwd: (x, y, z) => [z, y, -x], inv: (x, y, z) => [-z, y, x] },
  { fwd: (x, y, z) => [x, -z, y], inv: (x, y, z) => [x, z, -y] },
];

function rotateString(s, rot) {
  const out = new Array(54);
  for (let f = 0; f < 6; f++) {
    for (let n = 1; n <= 9; n++) {
      const [x, y, z] = coords(f, n);
      const [nx, ny, nz] = rot.fwd(x, y, z);
      const [mx, my, mz] = rot.fwd(...NORMALS[f]);
      out[POSNORM2IDX.get(key([nx, ny, nz]) + '|' + key([mx, my, mz]))] = s[9 * f + n - 1];
    }
  }
  return out.join('');
}

/** Relabel letters by the rotation's action on face normals, so the rotated string's centres are canonical again. */
function relabel(s, rot) {
  const sigma = [];
  for (let g = 0; g < 6; g++) {
    const [x, y, z] = rot.fwd(...NORMALS[g]);
    sigma.push(FACES[FACE_AT.get(key([x, y, z]))]);
  }
  return [...s].map((c) => sigma[FACES.indexOf(c)]).join('');
}

/** A move on face f in the rotated frame is a move on this face in the original frame. */
function moveMap(rot) {
  const m = [];
  for (let f = 0; f < 6; f++) {
    const [x, y, z] = rot.inv(...NORMALS[f]);
    m.push(FACES[FACE_AT.get(key([x, y, z]))]);
  }
  return m;
}

// ---------------------------------------------------------------- the solve
/** The shortest verified solution of one cube over the three axes, as a move string, or null. */
function solveCube(facelets) {
  const original = Cube.fromFacelets(facelets);
  if (original === null) return null;
  let best = null;
  for (const rot of ROTS) {
    const rotated = Cube.fromFacelets(relabel(rotateString(facelets, rot), rot));
    if (rotated === null) continue;
    const { moves } = solve(rotated, { maxLength: MAX_LENGTH, nodes: NODES_PER_AXIS, first: false });
    if (moves === null) continue;
    if (best !== null && moves.length >= best.length) continue;
    const mm = moveMap(rot);
    const back = moves.map((mv) => {
      const nm = moveName(mv);
      return mm[FACES.indexOf(nm[0])] + nm.slice(1);
    });
    const idx = parseMoves(back.join(' '));
    if (idx === null) continue;
    if (!Cube.fromFacelets(facelets).apply(idx).isSolved()) continue;
    best = back;
  }
  if (best !== null) return best.join(' ');
  // Last resort: the baseline's own first solution, so the instance is still answered.
  const { moves } = solve(original, { maxLength: MAX_LENGTH, first: true });
  return moves === null ? '' : moves.map(moveName).join(' ');
}

initTables();
for (const id of readdirSync(I).sort()) {
  const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const solution = solveCube(facelets);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), (solution ?? '') + '\n');
}
