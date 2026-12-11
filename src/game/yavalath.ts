export const RADIUS = 4;
export const BOARD_SIZE = 61;

export type Player = 1 | 2;
export type Board = Uint8Array;

export interface HexCell {
  index: number;
  q: number;
  r: number;
  x: number;
  y: number;
}

export interface GameResult {
  winner: Player | null;
  reason: 'line4' | 'line3' | 'draw';
  line: number[];
}

const DIRECTIONS: ReadonlyArray<readonly [number, number]> = [
  [1, 0],
  [1, -1],
  [0, -1],
  [-1, 0],
  [-1, 1],
  [0, 1],
];

const indexByKey = new Map<string, number>();
const key = (q: number, r: number) => `${q},${r}`;

/** Every cell of the standard Yavalath board: a hexagon, 5 cells per side (61 cells). */
export const CELLS: HexCell[] = [];

for (let q = -RADIUS; q <= RADIUS; q += 1) {
  for (let r = -RADIUS; r <= RADIUS; r += 1) {
    if (Math.abs(q + r) > RADIUS) continue;
    const index = CELLS.length;
    indexByKey.set(key(q, r), index);
    CELLS.push({
      index,
      q,
      r,
      x: Math.sqrt(3) * (q + r / 2),
      y: 1.5 * r,
    });
  }
}

export function cellIndex(q: number, r: number): number {
  return indexByKey.get(key(q, r)) ?? -1;
}

export const CENTER_INDEX = cellIndex(0, 0);

/**
 * RAY[cell * 6 + direction] gives the neighbour in that direction, or -1.
 * Directions: 0 (+q), 1 (+q,-r), 2 (-r), 3 (-q), 4 (-q,+r), 5 (+r).
 */
export const RAY = new Int16Array(BOARD_SIZE * 6).fill(-1);

for (const cell of CELLS) {
  for (let direction = 0; direction < 6; direction += 1) {
    const [dq, dr] = DIRECTIONS[direction];
    const neighbour = indexByKey.get(key(cell.q + dq, cell.r + dr));
    RAY[cell.index * 6 + direction] = neighbour ?? -1;
  }
}

export function createBoard(): Board {
  return new Uint8Array(BOARD_SIZE);
}

export function otherPlayer(player: Player): Player {
  return player === 1 ? 2 : 1;
}

/** 0 = nothing, 1 = the move wins, -1 = the move loses, 2 = full-board draw. */
export type MoveOutcome = 0 | 1 | -1 | 2;

/**
 * Fast rule check for the search tree. Same rules as evaluateMove, without
 * building the line arrays, so self-play allocates much less.
 */
export function moveOutcome(board: Board, index: number, player: Player): MoveOutcome {
  let losing = false;

  for (let axis = 0; axis < 3; axis += 1) {
    let length = 1;

    let cursor = RAY[index * 6 + axis + 3];
    while (cursor !== -1 && board[cursor] === player) {
      length += 1;
      cursor = RAY[cursor * 6 + axis + 3];
    }

    cursor = RAY[index * 6 + axis];
    while (cursor !== -1 && board[cursor] === player) {
      length += 1;
      cursor = RAY[cursor * 6 + axis];
    }

    if (length >= 4) return 1;
    if (length === 3) losing = true;
  }

  let full = true;
  for (let cell = 0; cell < BOARD_SIZE; cell += 1) {
    if (cell !== index && board[cell] === 0) {
      full = false;
      break;
    }
  }

  if (losing) return -1;
  return full ? 2 : 0;
}

/**
 * Check the position after `player` has placed a stone on `index`.
 *
 * A maximal line of 4 or more wins. A maximal line of exactly 3 loses,
 * unless the same move also completes a line of 4. A full board is a draw.
 */
export function evaluateMove(board: Board, index: number, player: Player): GameResult | null {
  let winningLine: number[] | null = null;
  let losingLine: number[] | null = null;

  for (let axis = 0; axis < 3; axis += 1) {
    const behind: number[] = [];
    let cursor = RAY[index * 6 + axis + 3];
    while (cursor !== -1 && board[cursor] === player) {
      behind.push(cursor);
      cursor = RAY[cursor * 6 + axis + 3];
    }

    const ahead: number[] = [];
    cursor = RAY[index * 6 + axis];
    while (cursor !== -1 && board[cursor] === player) {
      ahead.push(cursor);
      cursor = RAY[cursor * 6 + axis];
    }

    const length = behind.length + 1 + ahead.length;
    const line = [...behind.reverse(), index, ...ahead];

    if (length >= 4) {
      if (!winningLine || line.length > winningLine.length) winningLine = line;
    } else if (length === 3 && !losingLine) {
      losingLine = line;
    }
  }

  if (winningLine) return { winner: player, reason: 'line4', line: winningLine };
  if (losingLine) return { winner: otherPlayer(player), reason: 'line3', line: losingLine };
  const boardFull = board.every((value, cell) => value !== 0 || cell === index);
  if (boardFull) return { winner: null, reason: 'draw', line: [] };
  return null;
}
