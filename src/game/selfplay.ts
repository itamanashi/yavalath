import {
  BOARD_SIZE,
  createBoard,
  evaluateMove,
  moveOutcome,
  otherPlayer,
  type Board,
  type GameResult,
  type Player,
} from './yavalath';
import { encodeBoard, scanTactics } from './encoding';
import { chooseBotMove } from './bot';
import type { PolicyValueNet } from './nn';
import { SEARCH_CONFIG } from '../train/config';
import { calibratePositions, type CalibrationBin } from '../train/calibration';

const C_PUCT = SEARCH_CONFIG.c_puct;
const DIRICHLET_ALPHA = SEARCH_CONFIG.dirichletAlpha;
const DIRICHLET_WEIGHT = SEARCH_CONFIG.dirichletWeight;
const TEMPERATURE_PLIES = SEARCH_CONFIG.temperaturePlies;

export interface TrainingExample {
  x: Float32Array;
  policy: Float32Array;
  value: number;
  player: Player;
  /** The self-play game that produced this position, for a leak-free validation split. */
  game: number;
}

export interface SelfPlayGame {
  examples: TrainingExample[];
  moves: number[];
  result: GameResult;
  board: Board;
  /** Mean entropy of the policy target over the game, in nats. */
  meanPolicyEntropy: number;
  /** Predicted value against the real result, in 5 buckets. */
  calibration: CalibrationBin[];
}

export interface LiveMove {
  board: number[];
  turn: Player;
  moveNumber: number;
  lastMove: number;
}

interface Node {
  board: Board;
  player: Player;
  lastMove: number | null;
  move: number;
  parent: Node | null;
  children: Node[];
  prior: number;
  visits: number;
  valueSum: number;
  /** Network value for this node, from its own point of view. */
  valueEstimate: number;
  expanded: boolean;
  terminal: boolean;
  terminalValue: number;
}

function legalMoves(board: Board): number[] {
  const moves: number[] = [];
  for (let index = 0; index < BOARD_SIZE; index += 1) {
    if (board[index] === 0) moves.push(index);
  }
  return moves;
}

/**
 * A line3 loss is voluntary when the loser had a move that neither makes
 * three nor leaves the winner an immediate four. A block that makes three is
 * forced when the winner would otherwise win on the next move.
 */
export function isVoluntaryLine3Loss(
  board: Board,
  lastMove: number,
  winner: Player,
): boolean {
  const loser = otherPlayer(winner);
  const before = board.slice();
  before[lastMove] = 0;

  const threats: number[] = [];
  for (let index = 0; index < BOARD_SIZE; index += 1) {
    if (before[index] === 0 && moveOutcome(before, index, winner) === 1) {
      threats.push(index);
    }
  }

  for (let index = 0; index < BOARD_SIZE; index += 1) {
    if (before[index] !== 0) continue;
    if (moveOutcome(before, index, loser) === -1) continue;
    if (threats.length === 0) return true;
    if (threats.length === 1 && threats[0] === index) return true;
  }

  return false;
}

function randn(): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** Marsaglia-Tsang sampler, used for the Dirichlet exploration noise. */
function sampleGamma(shape: number): number {
  if (shape < 1) return sampleGamma(shape + 1) * Math.pow(Math.random(), 1 / shape);

  const d = shape - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);

  for (;;) {
    let x = 0;
    let v = 0;
    do {
      x = randn();
      v = 1 + c * x;
    } while (v <= 0);
    v = v * v * v;
    const u = Math.random();
    if (u < 1 - 0.0331 * x * x * x * x) return d * v;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

function expand(node: Node, net: PolicyValueNet, addNoise: boolean): number {
  let legal = legalMoves(node.board);

  if (legal.length === 0) {
    node.expanded = true;
    node.terminal = true;
    node.terminalValue = 0;
    return 0;
  }

  const me = node.player;
  const isRoot = node.parent === null;
  const tactics = scanTactics(node.board, me);
  const solved = (value: number) => {
    node.expanded = true;
    node.terminal = true;
    node.terminalValue = value;
    return value;
  };

  // Tactical solver: take a win, block a single threat, give up on a fork,
  // and never volunteer a line of three. It also prunes the tree, so the
  // network sees clean targets instead of random tactical blunders.
  const wins = legal.filter((move) => tactics.own[move] === 1);
  if (wins.length > 0) {
    if (!isRoot) return solved(1);
    legal = [wins[0]];
  } else {
    const threats = legal.filter((move) => tactics.opponent[move] === 1);
    if (threats.length >= 2 && !isRoot) return solved(-1);
    if (threats.length >= 1) {
      legal = [threats[0]];
    } else {
      // A move that makes three loses at once, unless it also makes four.
      // Keep it only when every legal move loses: then it is forced, and
      // dropping it would hide the loss from the search.
      const safe = legal.filter((move) => tactics.own[move] !== -1);
      if (safe.length > 0) legal = safe;
    }
  }

  const evaluation = net.evaluate(
    encodeBoard(node.board, node.player, node.lastMove, tactics),
  );
  node.valueEstimate = evaluation.value;
  const childPlayer = otherPlayer(node.player);

  for (const move of legal) {
    const nextBoard = node.board.slice();
    nextBoard[move] = node.player;
    const outcome = moveOutcome(nextBoard, move, node.player);
    // The stored value is seen from the child's point of view.
    const terminalValue = outcome === 1 ? -1 : outcome === -1 ? 1 : 0;

    node.children.push({
      board: nextBoard,
      player: childPlayer,
      lastMove: move,
      move,
      parent: node,
      children: [],
      prior: evaluation.policy[move],
      visits: 0,
      valueSum: 0,
      valueEstimate: 0,
      expanded: false,
      terminal: outcome !== 0,
      terminalValue,
    });
  }

  if (addNoise) {
    const noise = node.children.map(() => sampleGamma(DIRICHLET_ALPHA));
    const total = noise.reduce((sum, value) => sum + value, 0) || 1;
    for (let i = 0; i < node.children.length; i += 1) {
      node.children[i].prior =
        (1 - DIRICHLET_WEIGHT) * node.children[i].prior +
        DIRICHLET_WEIGHT * (noise[i] / total);
    }
  }

  node.expanded = true;
  return evaluation.value;
}

export interface SearchResult {
  counts: Float32Array;
  /** Network value at the root, from the side to move. */
  rootValue: number;
}

/**
 * MCTS guided by the network: the policy gives move priors,
 * the value replaces random playouts, and terminal rules end the branch.
 */
export function search(
  net: PolicyValueNet,
  board: Board,
  player: Player,
  lastMove: number | null,
  simulations: number,
  addNoise: boolean,
): SearchResult {
  const root: Node = {
    board: board.slice(),
    player,
    lastMove,
    move: -1,
    parent: null,
    children: [],
    prior: 1,
    visits: 0,
    valueSum: 0,
    valueEstimate: 0,
    expanded: false,
    terminal: false,
    terminalValue: 0,
  };

  let noiseApplied = false;

  for (let simulation = 0; simulation < simulations; simulation += 1) {
    let node = root;

    while (node.expanded && !node.terminal && node.children.length > 0) {
      const sqrtParent = Math.sqrt(Math.max(1, node.visits));
      let best: Node | null = null;
      let bestScore = -Infinity;

      const parentQ = node.visits > 0 ? node.valueSum / node.visits : node.valueEstimate;
      for (const child of node.children) {
        const q = child.terminal
          ? -child.terminalValue
          : child.visits > 0
            ? -child.valueSum / child.visits
            : parentQ;
        const u = (C_PUCT * child.prior * sqrtParent) / (1 + child.visits);
        const score = q + u;
        if (score > bestScore) {
          bestScore = score;
          best = child;
        }
      }

      if (!best) break;
      node = best;
    }

    let value: number;
    if (node.terminal) {
      value = node.terminalValue;
    } else {
      const useNoise = addNoise && node === root && !noiseApplied;
      if (useNoise) noiseApplied = true;
      value = expand(node, net, useNoise);
    }

    let backup = value;
    for (let current: Node | null = node; current !== null; current = current.parent) {
      current.visits += 1;
      current.valueSum += backup;
      backup = -backup;
    }
  }

  const counts = new Float32Array(BOARD_SIZE);
  for (const child of root.children) counts[child.move] = child.visits;

  return { counts, rootValue: root.valueEstimate };
}

export function chooseFromCounts(
  counts: Float32Array,
  board: Board,
  temperature: number,
): number {
  const legal = legalMoves(board);
  if (legal.length === 0) return -1;
  if (legal.length === 1) return legal[0];

  if (temperature <= 0.05) {
    let best = legal[0];
    let bestCount = -1;
    for (const move of legal) {
      if (counts[move] > bestCount) {
        bestCount = counts[move];
        best = move;
      }
    }
    return best;
  }

  let total = 0;
  const weights = legal.map((move) => {
    const weight = Math.pow(Math.max(0, counts[move]), 1 / temperature);
    total += weight;
    return weight;
  });

  if (total <= 0) return legal[Math.floor(Math.random() * legal.length)];

  let ticket = Math.random() * total;
  for (let i = 0; i < legal.length; i += 1) {
    ticket -= weights[i];
    if (ticket <= 0) return legal[i];
  }
  return legal[legal.length - 1];
}

/** Mean surprise of the policy target, in nats. Low means a confident policy. */
function policyEntropy(policy: Float32Array): number {
  let entropy = 0;
  for (let index = 0; index < policy.length; index += 1) {
    const value = policy[index];
    if (value > 0) entropy -= value * Math.log(value);
  }
  return entropy;
}

function policyFromCounts(counts: Float32Array, board: Board): Float32Array {
  const policy = new Float32Array(BOARD_SIZE);
  let total = 0;

  for (let index = 0; index < BOARD_SIZE; index += 1) {
    if (board[index] === 0 && counts[index] > 0) {
      policy[index] = counts[index];
      total += counts[index];
    }
  }

  if (total <= 0) {
    const legal = legalMoves(board);
    const share = 1 / Math.max(1, legal.length);
    for (const move of legal) policy[move] = share;
    return policy;
  }

  for (let index = 0; index < BOARD_SIZE; index += 1) policy[index] /= total;
  return policy;
}

export interface SelfPlayOptions {
  /** The colour that moves first. The board is symmetric, so Blue can start. */
  startingPlayer?: Player;
  /** Play two random opening stones instead of searching them. */
  randomOpening?: boolean;
  /** Game number, copied into each example for a leak-free validation split. */
  gameNumber?: number;
}

export function playSelfPlayGame(
  net: PolicyValueNet,
  simulations: number,
  onMove?: (live: LiveMove) => void,
  options: SelfPlayOptions = {},
): SelfPlayGame {
  const board = createBoard();
  const examples: TrainingExample[] = [];
  const moves: number[] = [];
  const predictions: number[] = [];
  let entropySum = 0;
  let entropyCount = 0;
  let player: Player = options.startingPlayer ?? 1;
  let lastMove: number | null = null;
  let ply = 0;
  const gameNumber = options.gameNumber ?? 0;

  const finish = (result: GameResult): SelfPlayGame => ({
    examples,
    moves,
    result,
    board,
    meanPolicyEntropy: entropyCount > 0 ? entropySum / entropyCount : 0,
    calibration: calibratePositions(
      predictions,
      examples.map((example) => example.value),
    ),
  });

  // Two random stones cannot end the game: each colour has only one stone.
  if (options.randomOpening) {
    for (let step = 0; step < 2; step += 1) {
      const legal = legalMoves(board);
      const move = legal[Math.floor(Math.random() * legal.length)];
      moves.push(move);
      board[move] = player;
      lastMove = move;
      ply += 1;
      onMove?.({
        board: Array.from(board),
        turn: otherPlayer(player),
        moveNumber: ply,
        lastMove: move,
      });
      player = otherPlayer(player);
    }
  }

  for (;;) {
    const { counts, rootValue } = search(net, board, player, lastMove, simulations, true);
    const policy = policyFromCounts(counts, board);
    const temperature = ply < TEMPERATURE_PLIES ? 1 : 0;
    const move = chooseFromCounts(counts, board, temperature);

    if (move < 0) {
      for (const example of examples) example.value = 0;
      return finish({ winner: null, reason: 'draw', line: [] });
    }

    predictions.push(rootValue);
    entropySum += policyEntropy(policy);
    entropyCount += 1;

    examples.push({
      x: encodeBoard(board, player, lastMove),
      policy,
      value: 0,
      player,
      game: gameNumber,
    });

    moves.push(move);
    board[move] = player;
    lastMove = move;
    ply += 1;

    const result = evaluateMove(board, move, player);
    onMove?.({
      board: Array.from(board),
      turn: otherPlayer(player),
      moveNumber: ply,
      lastMove: move,
    });

    if (result) {
      for (const example of examples) {
        example.value =
          result.winner === null ? 0 : result.winner === example.player ? 1 : -1;
      }
      return finish(result);
    }

    player = otherPlayer(player);
  }
}

/** One game between two networks, from an optional shared opening. */
export function playArenaGame(
  blackNet: PolicyValueNet,
  blueNet: PolicyValueNet,
  simulations: number,
  opening: readonly number[] = [],
): Player | null {
  const board = createBoard();
  let player: Player = 1;
  let lastMove: number | null = null;

  for (const move of opening) {
    if (move < 0 || move >= BOARD_SIZE || board[move] !== 0) break;
    board[move] = player;
    lastMove = move;
    const outcome = moveOutcome(board, move, player);
    if (outcome === 1) return player;
    if (outcome === -1) return otherPlayer(player);
    if (outcome === 2) return null;
    player = otherPlayer(player);
  }

  for (;;) {
    const model = player === 1 ? blackNet : blueNet;
    const { counts } = search(model, board, player, lastMove, simulations, false);
    const move = chooseFromCounts(counts, board, 0);
    if (move < 0) return null;

    board[move] = player;
    lastMove = move;
    const outcome = moveOutcome(board, move, player);
    if (outcome === 1) return player;
    if (outcome === -1) return otherPlayer(player);
    if (outcome === 2) return null;
    player = otherPlayer(player);
  }
}

function randomOpening(): number[] {
  const first = Math.floor(Math.random() * BOARD_SIZE);
  let second = Math.floor(Math.random() * BOARD_SIZE);
  while (second === first) second = Math.floor(Math.random() * BOARD_SIZE);
  return [first, second];
}

/**
 * Head-to-head score of the current network against a frozen reference.
 * Each random opening is played twice, once with each colour, so the colour
 * does not decide the match. 0.5 means equal strength.
 */
export function playArenaMatch(
  currentNet: PolicyValueNet,
  referenceNet: PolicyValueNet,
  simulations: number,
  games: number,
): number {
  const pairs = Math.max(1, Math.floor(games / 2));
  let score = 0;

  for (let pair = 0; pair < pairs; pair += 1) {
    const opening = randomOpening();

    const asBlack = playArenaGame(currentNet, referenceNet, simulations, opening);
    score += asBlack === null ? 0.5 : asBlack === 1 ? 1 : 0;

    const asBlue = playArenaGame(referenceNet, currentNet, simulations, opening);
    score += asBlue === null ? 0.5 : asBlue === 2 ? 1 : 0;
  }

  return score / (pairs * 2);
}

/** 1 = the network wins, 0.5 = draw, 0 = the fixed bot wins. */
export function playEvaluationGame(
  net: PolicyValueNet,
  netPlayer: Player,
  simulations: number,
): number {
  const board = createBoard();
  let player: Player = 1;
  let lastMove: number | null = null;

  // Two random stones keep the six test games different; without them the
  // same net and the same bot would replay the same game.
  for (let step = 0; step < 2; step += 1) {
    const legal = legalMoves(board);
    if (legal.length === 0) return 0.5;
    const openingMove = legal[Math.floor(Math.random() * legal.length)];
    board[openingMove] = player;
    lastMove = openingMove;
    player = otherPlayer(player);
  }

  for (;;) {
    let move: number;

    if (player === netPlayer) {
      const { counts } = search(net, board, player, lastMove, simulations, false);
      move = chooseFromCounts(counts, board, 0);
    } else {
      move = chooseBotMove(board, player);
    }

    if (move < 0) return 0.5;

    board[move] = player;
    const result = evaluateMove(board, move, player);

    if (result) {
      if (result.winner === null) return 0.5;
      return result.winner === netPlayer ? 1 : 0;
    }

    lastMove = move;
    player = otherPlayer(player);
  }
}
