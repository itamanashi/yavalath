import { BOARD_SIZE, type Board, type Player } from './yavalath';

export const INPUT_SIZE = BOARD_SIZE * 3;

/**
 * Board from the point of view of the player to move:
 * plane 0 = own stones, plane 1 = opponent stones, plane 2 = last move.
 */
export function encodeBoard(
  board: Board,
  player: Player,
  lastMove: number | null,
): Float32Array {
  const input = new Float32Array(INPUT_SIZE);

  for (let index = 0; index < BOARD_SIZE; index += 1) {
    const value = board[index];
    if (value === player) input[index] = 1;
    else if (value !== 0) input[BOARD_SIZE + index] = 1;
  }

  if (lastMove !== null && lastMove >= 0 && lastMove < BOARD_SIZE) {
    input[BOARD_SIZE * 2 + lastMove] = 1;
  }

  return input;
}

export function isLegal(input: Float32Array, index: number): boolean {
  return input[index] === 0 && input[BOARD_SIZE + index] === 0;
}
