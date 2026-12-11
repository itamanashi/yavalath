import type { CalibrationBin } from './calibration';

export type TrainSpeed = 'slow' | 'normal' | 'fast';
export type TrainerStatus = 'idle' | 'running' | 'pausing' | 'paused';

export interface TrainMetrics {
  games: number;
  positions: number;
  steps: number;
  policyLoss: number | null;
  valueLoss: number | null;
  totalLoss: number | null;
  evalWinRate: number | null;
  arenaScore: number | null;
  arenaGamesPlayed: number;
  arenaScoreReferenceGame: number | null;
  referenceGame: number | null;
  arenaPromotions: number[];
  avgLength: number | null;
  blackWins: number;
  blueWins: number;
  draws: number;
  firstPlayerGames: number;
  firstPlayerWins: number;
  validationGame: number | null;
  arenaElo: number | null;
  referenceElo: number;
  line3Losses: number;
  line3VoluntaryLosses: number;
  line3VoluntaryGames: number;
  line3Games: number;
  line3RecentLosses: number;
  line3VoluntaryRecentLosses: number;
  line3RecentGames: number;
  /** Moves played on each of the 61 cells, in board order. */
  cellMoves: number[];
  /** Losing moves (the one that made three) on each cell. */
  cellLosses: number[];
  /** Value calibration: predicted value against the real result. */
  valueBins: CalibrationBin[];
  resumeWarning: string | null;
  lastResult: string | null;
  lastResultWinner: 1 | 2 | null;
}

export interface TrainingPoint {
  game: number;
  policyLoss: number | null;
  valueLoss: number | null;
  valPolicyLoss: number | null;
  valValueLoss: number | null;
  validationGame?: number | null;
  avgLength: number | null;
  evalWinRate: number | null;
  arenaScore: number | null;
  arenaGamesPlayed: number | null;
  arenaElo?: number | null;
  referenceElo?: number | null;
  /** 1 when this game ended on a line3 loss, 0 otherwise. */
  line3Loss?: number | null;
  /** 1 when that line3 loss was voluntary. */
  line3Voluntary?: number | null;
  /** 1 = Noir won, 2 = Bleu won, 0 = draw. */
  result?: 0 | 1 | 2 | null;
  /** 1 = the first player won, -1 = the second won, 0 = draw. */
  firstPlayerResult?: -1 | 0 | 1 | null;
  /** Mean entropy of the policy target over the game, in nats. */
  policyEntropy?: number | null;
}

export interface LiveGame {
  number: number;
  board: number[];
  turn: 1 | 2;
  moveNumber: number;
  lastMove: number | null;
  finished: boolean;
  winner: 1 | 2 | null;
}

export interface RecentResult {
  game: number;
  text: string;
  winner: 1 | 2 | null;
}

export interface CheckpointInfo {
  game: number;
  savedAt: number;
}

export interface CheckpointCopyInfo {
  /** IndexedDB key of the copy. */
  key: string;
  name: string;
  savedAt: number;
  games: number;
  elo: number | null;
}

export type TrainCommand =
  | { type: 'start' | 'pause' | 'reset' | 'save' | 'list-copies' }
  | { type: 'speed'; speed: TrainSpeed }
  | { type: 'save-copy'; name: string }
  | { type: 'restore-copy'; key: string };

export type TrainerEvent =
  | { type: 'reset' }
  | { type: 'status'; status: TrainerStatus }
  | { type: 'activity'; text: string }
  | { type: 'live'; live: LiveGame }
  | { type: 'metrics'; metrics: TrainMetrics; point: TrainingPoint }
  | {
      type: 'restored';
      metrics: TrainMetrics;
      points: TrainingPoint[];
      recent: RecentResult[];
      savedAt: number;
    }
  | { type: 'checkpoint'; game: number; savedAt: number }
  | { type: 'copies'; copies: CheckpointCopyInfo[] }
  | { type: 'copy-restored'; games: number }
  | { type: 'error'; message: string };

export type ArenaCommand =
  | { type: 'start'; keyA: string; keyB: string; games: number }
  | { type: 'stop' };

export interface ArenaProgress {
  played: number;
  total: number;
  winsA: number;
  draws: number;
  winsB: number;
}

export type ArenaEvent =
  | ({ type: 'progress' } & ArenaProgress)
  | ({ type: 'done' } & ArenaProgress)
  | { type: 'error'; message: string };

export const EMPTY_METRICS: TrainMetrics = {
  games: 0,
  positions: 0,
  steps: 0,
  policyLoss: null,
  valueLoss: null,
  totalLoss: null,
  evalWinRate: null,
  arenaScore: null,
  arenaGamesPlayed: 0,
  arenaScoreReferenceGame: null,
  referenceGame: null,
  arenaPromotions: [],
  avgLength: null,
  blackWins: 0,
  blueWins: 0,
  draws: 0,
  firstPlayerGames: 0,
  firstPlayerWins: 0,
  validationGame: null,
  arenaElo: null,
  referenceElo: 1000,
  line3Losses: 0,
  line3VoluntaryLosses: 0,
  line3VoluntaryGames: 0,
  line3Games: 0,
  line3RecentLosses: 0,
  line3VoluntaryRecentLosses: 0,
  line3RecentGames: 0,
  cellMoves: [],
  cellLosses: [],
  valueBins: [],
  resumeWarning: null,
  lastResult: null,
  lastResultWinner: null,
};
