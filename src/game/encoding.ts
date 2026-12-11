import {
  BOARD_SIZE,
  moveOutcome,
  otherPlayer,
  type Board,
  type Player,
} from './yavalath';

/** Planes: own, opponent, last move, own wins, own losses, opponent wins, opponent losses. */
export const INPUT_PLANES = 7;
export const LEGACY_INPUT_PLANES = 3;
export const INPUT_SIZE = BOARD_SIZE * INPUT_PLANES;
export const LEGACY_INPUT_SIZE = BOARD_SIZE * LEGACY_INPUT_PLANES;

export interface TacticalScan {
  own: Int8Array;
  opponent: Int8Array;
}

/** One rule scan for the four tactical planes and the MCTS solver. */
export function scanTactics(board: Board, player: Player): TacticalScan {
  const own = new Int8Array(BOARD_SIZE);
  const opponent = new Int8Array(BOARD_SIZE);
  const other = otherPlayer(player);

  for (let index = 0; index < BOARD_SIZE; index += 1) {
    if (board[index] !== 0) continue;
    own[index] = moveOutcome(board, index, player);
    opponent[index] = moveOutcome(board, index, other);
  }

  return { own, opponent };
}

/**
 * Board from the point of view of the player to move:
 * plane 0 = own stones, plane 1 = opponent stones, plane 2 = last move.
 * Planes 3 to 6 are tactical: immediate wins and immediate losses (a line of
 * three) for each side. They give the network the same facts the solver uses.
 */
export function encodeBoard(
  board: Board,
  player: Player,
  lastMove: number | null,
  tactics?: TacticalScan,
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

  const scan = tactics ?? scanTactics(board, player);
  for (let index = 0; index < BOARD_SIZE; index += 1) {
    if (board[index] !== 0) continue;

    const own = scan.own[index];
    if (own === 1) input[BOARD_SIZE * 3 + index] = 1;
    else if (own === -1) input[BOARD_SIZE * 4 + index] = 1;

    const theirs = scan.opponent[index];
    if (theirs === 1) input[BOARD_SIZE * 5 + index] = 1;
    else if (theirs === -1) input[BOARD_SIZE * 6 + index] = 1;
  }

  return input;
}

export function isLegal(input: Float32Array, index: number): boolean {
  return input[index] === 0 && input[BOARD_SIZE + index] === 0;
}

/**
 * Converts a 3-plane sample to the 7-plane encoding. The sample keeps its
 * point of view: plane 0 becomes the "own" stones of player 1, plane 1 the
 * opponent stones. The policy and value targets do not change.
 */
export function migrateLegacyInput(input: Float32Array): Float32Array | null {
  if (input.length !== LEGACY_INPUT_SIZE) return null;

  const board = new Uint8Array(BOARD_SIZE);
  for (let index = 0; index < BOARD_SIZE; index += 1) {
    if (input[index] === 1) board[index] = 1;
    else if (input[BOARD_SIZE + index] === 1) board[index] = 2;
  }

  let lastMove: number | null = null;
  for (let index = 0; index < BOARD_SIZE; index += 1) {
    if (input[BOARD_SIZE * 2 + index] === 1) {
      lastMove = index;
      break;
    }
  }

  return encodeBoard(board, 1, lastMove);
}
