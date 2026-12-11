import {
  BOARD_SIZE,
  evaluateMove,
  otherPlayer,
  type Board,
  type Player,
} from './yavalath';

/**
 * Lightweight Monte Carlo tree search with tactical playouts.
 * It is a placeholder opponent. A Leela-style network can replace `chooseMove` later:
 * the rest of the app only depends on this function's signature.
 */

const EXPLORATION = 1.15;
const MAX_ITERATIONS = 40_000;

interface TreeNode {
  player: Player;
  move: number;
  parent: TreeNode | null;
  children: TreeNode[];
  untried: number[];
  visits: number;
  wins: number;
  terminal: boolean;
  terminalWinner: number | null;
}

function emptyCells(board: Board): number[] {
  const cells: number[] = [];
  for (let index = 0; index < BOARD_SIZE; index += 1) {
    if (board[index] === 0) cells.push(index);
  }
  return cells;
}

function removeAt(list: number[], index: number): void {
  list[index] = list[list.length - 1];
  list.pop();
}

function shuffle<T>(items: T[]): T[] {
  for (let i = items.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [items[i], items[j]] = [items[j], items[i]];
  }
  return items;
}

function findImmediateWin(board: Board, moves: number[], player: Player): number {
  for (const move of moves) {
    board[move] = player;
    const result = evaluateMove(board, move, player);
    board[move] = 0;
    if (result?.reason === 'line4') return move;
  }
  return -1;
}

function isLosingMove(board: Board, move: number, player: Player): boolean {
  board[move] = player;
  const result = evaluateMove(board, move, player);
  board[move] = 0;
  return result?.reason === 'line3';
}

/** A quick game: always take a win, otherwise prefer safe moves. Returns the winner (0 = draw). */
function playout(start: Board, startPlayer: Player): number {
  const board = start.slice();
  const available = emptyCells(board);
  let player = startPlayer;

  while (available.length > 0) {
    let winningMove = -1;
    let forcedLoss = -1;
    const safeMoves: number[] = [];

    for (const move of available) {
      board[move] = player;
      const result = evaluateMove(board, move, player);
      board[move] = 0;

      if (!result) safeMoves.push(move);
      else if (result.reason === 'line4') {
        winningMove = move;
        break;
      } else if (result.reason === 'line3') {
        if (forcedLoss === -1) forcedLoss = move;
      } else {
        safeMoves.push(move);
      }
    }

    if (winningMove !== -1) return player;

    const choice =
      safeMoves.length > 0
        ? safeMoves[Math.floor(Math.random() * safeMoves.length)]
        : forcedLoss !== -1
          ? forcedLoss
          : available[Math.floor(Math.random() * available.length)];

    removeAt(available, available.indexOf(choice));
    board[choice] = player;
    const result = evaluateMove(board, choice, player);

    if (result) {
      if (result.reason === 'line3') return otherPlayer(player);
      if (result.reason === 'line4') return player;
      return 0;
    }

    player = otherPlayer(player);
  }

  return 0;
}

function uct(parent: TreeNode, child: TreeNode): number {
  return (
    child.wins / child.visits +
    EXPLORATION * Math.sqrt(Math.log(parent.visits) / child.visits)
  );
}

export function chooseMove(board: Board, player: Player, timeMs: number): number {
  const available = emptyCells(board);
  if (available.length === 0) return -1;

  const immediateWin = findImmediateWin(board, available, player);
  if (immediateWin !== -1) return immediateWin;

  const safeCandidates = available.filter((move) => !isLosingMove(board, move, player));
  const candidates = safeCandidates.length > 0 ? safeCandidates : available;

  const root: TreeNode = {
    player,
    move: -1,
    parent: null,
    children: [],
    untried: shuffle(candidates.slice()),
    visits: 0,
    wins: 0,
    terminal: false,
    terminalWinner: null,
  };

  const rootBoard = board.slice();
  const deadline = performance.now() + timeMs;
  let iterations = 0;

  while (iterations < MAX_ITERATIONS && performance.now() < deadline) {
    iterations += 1;
    const simulation = rootBoard.slice();
    let node = root;

    while (!node.terminal && node.untried.length === 0 && node.children.length > 0) {
      let best = node.children[0];
      let bestScore = -Infinity;
      for (const child of node.children) {
        const score = uct(node, child);
        if (score > bestScore) {
          bestScore = score;
          best = child;
        }
      }
      simulation[best.move] = node.player;
      node = best;
    }

    if (!node.terminal && node.untried.length > 0) {
      const pick = Math.floor(Math.random() * node.untried.length);
      const move = node.untried[pick];
      removeAt(node.untried, pick);
      simulation[move] = node.player;

      const result = evaluateMove(simulation, move, node.player);
      const child: TreeNode = {
        player: otherPlayer(node.player),
        move,
        parent: node,
        children: [],
        untried: result ? [] : emptyCells(simulation),
        visits: 0,
        wins: 0,
        terminal: result !== null,
        terminalWinner: result ? (result.winner ?? 0) : null,
      };
      node.children.push(child);
      node = child;
    }

    const winner = node.terminal ? (node.terminalWinner as number) : playout(simulation, node.player);

    for (let current: TreeNode | null = node; current !== null; current = current.parent) {
      current.visits += 1;
      if (current.parent) {
        current.wins += winner === 0 ? 0.5 : winner === current.parent.player ? 1 : 0;
      }
    }
  }

  let best = root.children[0];
  if (!best) return candidates[0];

  for (const child of root.children) {
    if (child.visits > best.visits) best = child;
    else if (child.visits === best.visits && child.wins > best.wins) best = child;
  }

  return best.move;
}
