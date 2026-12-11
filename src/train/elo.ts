export interface EloHistoryPoint {
  x: number;
  elo: number;
  reference: number;
}

/** Elo difference for a score against a reference, clamped away from 0 and 1. */
export function eloFromScore(score: number, reference: number): number {
  const clamped = Math.min(0.99, Math.max(0.01, score));
  return Math.round(reference + 400 * Math.log10(clamped / (1 - clamped)));
}

/**
 * Rebuilds the Elo after each arena match from the stored scores. The
 * reference moves only when the score reaches the promotion threshold, so
 * the chain matches the worker's live calculation.
 */
export function buildEloHistory(
  steps: Array<{ game: number; arenaScore: number | null }>,
  promotions: number[],
  initialElo: number,
): EloHistoryPoint[] {
  const promoted = new Set(promotions);
  let reference = initialElo;
  const history: EloHistoryPoint[] = [];

  for (const step of steps) {
    if (step.arenaScore === null || !Number.isFinite(step.arenaScore)) continue;
    const elo = eloFromScore(step.arenaScore, reference);
    history.push({ x: step.game, elo, reference });
    if (promoted.has(step.game)) reference = elo;
  }

  return history;
}
