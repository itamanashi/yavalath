import {
  BOARD_SIZE,
  CELLS,
  RAY,
  moveOutcome,
  otherPlayer,
  type Board,
  type Player,
} from './yavalath';

function legalMoves(board: Board): number[] {
  const moves: number[] = [];
  for (let index = 0; index < BOARD_SIZE; index += 1) {
    if (board[index] === 0) moves.push(index);
  }
  return moves;
}

function pick(moves: number[]): number {
  return moves[Math.floor(Math.random() * moves.length)];
}

/**
 * Fixed evaluation opponent. It plays a winning move, never plays a move that
 * makes three in a row, blocks an opponent win, and otherwise clusters near
 * the centre. It is much stronger than random play, but still simple.
 */
export function chooseBotMove(board: Board, player: Player): number {
  const legal = legalMoves(board);
  if (legal.length === 0) return -1;
  if (legal.length === 1) return legal[0];

  const winning: number[] = [];
  const safe: number[] = [];

  for (const move of legal) {
    const outcome = moveOutcome(board, move, player);
    if (outcome === 1) winning.push(move);
    else if (outcome !== -1) safe.push(move);
  }

  if (winning.length > 0) return pick(winning);
  if (safe.length === 0) return pick(legal);

  const opponent = otherPlayer(player);
  const blocks = safe.filter((move) => moveOutcome(board, move, opponent) === 1);
  if (blocks.length > 0) return pick(blocks);

  let best = safe[0];
  let bestScore = -Infinity;

  for (const move of safe) {
    const cell = CELLS[move];
    let neighbours = 0;

    for (let direction = 0; direction < 6; direction += 1) {
      const neighbour = RAY[move * 6 + direction];
      if (neighbour !== -1 && board[neighbour] !== 0) neighbours += 1;
    }

    const distance = (Math.abs(cell.q) + Math.abs(cell.r) + Math.abs(cell.q + cell.r)) / 2;
    const score = neighbours * 4 - distance * 2 + Math.random() * 1.5;

    if (score > bestScore) {
      bestScore = score;
      best = move;
    }
  }

  return best;
}
