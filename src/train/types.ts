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
  referenceGame: number | null;
  arenaPromotions: number[];
  avgLength: number | null;
  blackWins: number;
  blueWins: number;
  draws: number;
  line3Losses: number;
  line3Games: number;
  line3RecentLosses: number;
  line3RecentGames: number;
  lastResult: string | null;
  lastResultWinner: 1 | 2 | null;
}

export interface TrainingPoint {
  game: number;
  policyLoss: number | null;
  valueLoss: number | null;
  valPolicyLoss: number | null;
  valValueLoss: number | null;
  avgLength: number | null;
  evalWinRate: number | null;
  arenaScore: number | null;
  arenaGamesPlayed: number | null;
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

export interface TrainCommand {
  type: 'start' | 'pause' | 'reset' | 'speed' | 'save';
  speed?: TrainSpeed;
}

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
  referenceGame: null,
  arenaPromotions: [],
  avgLength: null,
  blackWins: 0,
  blueWins: 0,
  draws: 0,
  line3Losses: 0,
  line3Games: 0,
  line3RecentLosses: 0,
  line3RecentGames: 0,
  lastResult: null,
  lastResultWinner: null,
};
