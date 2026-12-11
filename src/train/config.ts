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
  arenaEvery: 100,
  arenaGames: 20,
  arenaSimulations: 32,
  arenaWindowGames: 200,
  arenaPromotionScore: 0.6,
  checkpointEvery: 5,
  checkpointMinIntervalMs: 3000,
  validationSize: 256,
  validationStartGame: 1_000,
  validationMinBuffer: 2_048,
  validationEvery: 100,
  learningRate: 0.0018,
  learningRateHorizon: 1000,
  simulations: {
    slow: 48,
    normal: 24,
    fast: 8,
  } as Record<TrainSpeed, number>,
  trainSteps: {
    slow: 8,
    normal: 6,
    fast: 4,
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
