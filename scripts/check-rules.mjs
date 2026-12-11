import assert from 'node:assert/strict';
import {
  BOARD_SIZE,
  CELLS,
  RAY,
  cellIndex,
  createBoard,
  evaluateMove,
  moveOutcome,
  otherPlayer,
} from '../src/game/yavalath.ts';

assert.equal(CELLS.length, 61, 'board has 61 cells');
assert.equal(BOARD_SIZE, 61);
assert.equal(cellIndex(0, 0), 30, 'center index');

for (const cell of CELLS) {
  for (let d = 0; d < 6; d += 1) {
    const neighbour = RAY[cell.index * 6 + d];
    if (neighbour !== -1) {
      assert.equal(RAY[neighbour * 6 + ((d + 3) % 6)], cell.index, 'rays are symmetric');
    }
  }
}

function boardWith(stones, player) {
  const board = createBoard();
  for (const [q, r] of stones) board[cellIndex(q, r)] = player;
  return board;
}

const four = evaluateMove(boardWith([[-2, 0], [-1, 0], [0, 0]], 1), cellIndex(1, 0), 1);
assert.equal(four?.reason, 'line4');
assert.equal(four?.winner, 1);
assert.equal(four?.line.length, 4);

const three = evaluateMove(boardWith([[-1, 0], [0, 0]], 1), cellIndex(1, 0), 1);
assert.equal(three?.reason, 'line3');
assert.equal(three?.winner, 2);

const gapWin = evaluateMove(boardWith([[-2, 0], [-1, 0], [1, 0]], 1), cellIndex(0, 0), 1);
assert.equal(gapWin?.reason, 'line4', 'gap fill wins with four');

const precedence = evaluateMove(
  boardWith([[-2, 0], [-1, 0], [1, 0], [0, -2], [0, -1]], 1),
  cellIndex(0, 0),
  1,
);
assert.equal(precedence?.reason, 'line4', 'win beats simultaneous loss');

const quiet = evaluateMove(boardWith([[-1, 0]], 1), cellIndex(0, 0), 1);
assert.equal(quiet, null);

assert.equal(moveOutcome(boardWith([[-2, 0], [-1, 0], [0, 0]], 1), cellIndex(1, 0), 1), 1);
assert.equal(moveOutcome(boardWith([[-1, 0], [0, 0]], 1), cellIndex(1, 0), 1), -1);
assert.equal(moveOutcome(boardWith([[-1, 0]], 1), cellIndex(0, 0), 1), 0);

const full = createBoard();
full.fill(2);
full[cellIndex(0, 0)] = 0;
const draw = evaluateMove(full, cellIndex(0, 0), 1);
assert.equal(draw?.reason, 'draw');
assert.equal(draw?.winner, null);
assert.equal(moveOutcome(full, cellIndex(0, 0), 1), 2);

for (let game = 0; game < 80; game += 1) {
  const board = createBoard();
  let player = 1;
  let finished = false;

  for (let moveNumber = 0; moveNumber < 61; moveNumber += 1) {
    const free = [];
    for (let i = 0; i < 61; i += 1) if (board[i] === 0) free.push(i);
    if (free.length === 0) break;

    const move = free[Math.floor(Math.random() * free.length)];
    board[move] = player;
    const outcome = evaluateMove(board, move, player);

    if (outcome) {
      assert.ok(outcome.reason === 'draw' || outcome.winner !== null);
      if (outcome.reason === 'line3') assert.equal(outcome.winner, otherPlayer(player));
      if (outcome.reason === 'line4') assert.equal(outcome.winner, player);
      finished = true;
      break;
    }

    player = otherPlayer(player);
  }

  assert.ok(finished, 'random self-play reaches a result');
}

// The fast search check must agree with the full rule result on random games.
for (let game = 0; game < 80; game += 1) {
  const board = createBoard();
  let player = 1;

  for (let moveNumber = 0; moveNumber < 61; moveNumber += 1) {
    const free = [];
    for (let i = 0; i < 61; i += 1) if (board[i] === 0) free.push(i);
    if (free.length === 0) break;

    const move = free[Math.floor(Math.random() * free.length)];
    board[move] = player;
    const outcome = moveOutcome(board, move, player);
    const result = evaluateMove(board, move, player);
    const expected = !result
      ? 0
      : result.reason === 'draw'
        ? 2
        : result.winner === player
          ? 1
          : -1;

    assert.equal(outcome, expected, 'fast outcome matches the full rules');
    if (result) break;
    player = otherPlayer(player);
  }
}

console.log('Rules checks passed.');
