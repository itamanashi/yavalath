import type { TrainSpeed } from './types';

/**
 * One place for every training setting. The worker uses it, and the
 * "copy report" button sends the same values back for analysis.
 */
export const TRAINING_CONFIG = {
  batchSize: 48,
  minBuffer: 128,
  maxBuffer: 40_000,
  lengthWindow: 20,
  evalEvery: 200,
  evalGames: 20,
  evalSimulations: 32,
  // 200 games at once, less often: the score does not mix network versions.
  arenaEvery: 1_000,
  arenaGames: 200,
  arenaSimulations: 32,
  arenaPromotionScore: 0.6,
  arenaInitialElo: 1_000,
  // The 7-plane replay buffer is large. Keep the most recent positions in the
  // checkpoint and save often enough that a reload loses little work.
  checkpointEvery: 5,
  checkpointMinIntervalMs: 10_000,
  checkpointBufferSize: 20_000,
  validationSize: 256,
  validationStartGame: 1_000,
  validationMinBuffer: 2_048,
  validationEvery: 100,
  validationRefreshEvery: 2_000,
  learningRate: 0.0018,
  learningRateHorizon: 1000,
  simulations: {
    slow: 48,
    normal: 24,
    fast: 8,
  } as Record<TrainSpeed, number>,
  // Two steps per game: with 7 planes, more replay per game overfits at equal time.
  trainSteps: {
    slow: 2,
    normal: 2,
    fast: 2,
  } as Record<TrainSpeed, number>,
} as const;

export const SPEED_LABEL: Record<TrainSpeed, string> = {
  slow: 'Lent',
  normal: 'Normal',
  fast: 'Rapide',
};

export const SEARCH_CONFIG = {
  c_puct: 1.7,
  dirichletAlpha: 0.3,
  dirichletWeight: 0.25,
  temperaturePlies: 12,
} as const;
