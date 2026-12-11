import type { TrainingPoint } from './types';

/** Number of games grouped into one displayed average. */
export const METRIC_STEP = 100;

export interface MetricStep {
  /** Last game of the step, used as the x position. */
  game: number;
  /** Number of per-game points in the step. */
  games: number;
  policyLoss: number | null;
  valueLoss: number | null;
  totalLoss: number | null;
  valPolicyLoss: number | null;
  valValueLoss: number | null;
  valTotalLoss: number | null;
  evalWinRate: number | null;
  avgLength: number | null;
  arenaScore: number | null;
  arenaGamesPlayed: number | null;
}

interface Accumulator {
  end: number;
  maxGame: number;
  games: number;
  policySum: number;
  policyCount: number;
  valueSum: number;
  valueCount: number;
  totalSum: number;
  totalCount: number;
  valPolicySum: number;
  valPolicyCount: number;
  valValueSum: number;
  valValueCount: number;
  valTotalSum: number;
  valTotalCount: number;
  evalSum: number;
  evalCount: number;
  lengthSum: number;
  lengthCount: number;
  arenaScore: number | null;
  arenaGamesPlayed: number | null;
}

function finite(value: number | null | undefined): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function mean(sum: number, count: number): number | null {
  return count > 0 ? sum / count : null;
}

/**
 * Groups per-game points into fixed steps (100 games by default) and averages
 * each metric. The last step can be incomplete; its x is the last game played.
 */
/** Last step that has a usable value for one metric. */
export function latestMetricStep(
  steps: MetricStep[],
  hasValue: (step: MetricStep) => boolean,
): MetricStep | null {
  for (let index = steps.length - 1; index >= 0; index -= 1) {
    if (hasValue(steps[index])) return steps[index];
  }
  return null;
}

export function buildMetricSteps(
  points: TrainingPoint[],
  step = METRIC_STEP,
): MetricStep[] {
  const width = Math.max(1, Math.floor(step));
  const buckets = new Map<number, Accumulator>();

  for (const point of points) {
    if (!Number.isFinite(point.game) || point.game <= 0) continue;

    const bucket = Math.ceil(point.game / width);
    let acc = buckets.get(bucket);

    if (!acc) {
      acc = {
        end: bucket * width,
        maxGame: point.game,
        games: 0,
        policySum: 0,
        policyCount: 0,
        valueSum: 0,
        valueCount: 0,
        totalSum: 0,
        totalCount: 0,
        valPolicySum: 0,
        valPolicyCount: 0,
        valValueSum: 0,
        valValueCount: 0,
        valTotalSum: 0,
        valTotalCount: 0,
        evalSum: 0,
        evalCount: 0,
        lengthSum: 0,
        lengthCount: 0,
        arenaScore: null,
        arenaGamesPlayed: null,
      };
      buckets.set(bucket, acc);
    }

    acc.games += 1;
    acc.maxGame = Math.max(acc.maxGame, point.game);

    if (finite(point.policyLoss)) {
      acc.policySum += point.policyLoss;
      acc.policyCount += 1;
    }
    if (finite(point.valueLoss)) {
      acc.valueSum += point.valueLoss;
      acc.valueCount += 1;
    }
    if (finite(point.policyLoss) && finite(point.valueLoss)) {
      acc.totalSum += point.policyLoss + point.valueLoss;
      acc.totalCount += 1;
    }
    if (finite(point.valPolicyLoss)) {
      acc.valPolicySum += point.valPolicyLoss;
      acc.valPolicyCount += 1;
    }
    if (finite(point.valValueLoss)) {
      acc.valValueSum += point.valValueLoss;
      acc.valValueCount += 1;
    }
    if (finite(point.valPolicyLoss) && finite(point.valValueLoss)) {
      acc.valTotalSum += point.valPolicyLoss + point.valValueLoss;
      acc.valTotalCount += 1;
    }
    if (finite(point.evalWinRate)) {
      acc.evalSum += point.evalWinRate;
      acc.evalCount += 1;
    }
    if (finite(point.avgLength)) {
      acc.lengthSum += point.avgLength;
      acc.lengthCount += 1;
    }
    if (finite(point.arenaScore)) {
      acc.arenaScore = point.arenaScore;
      acc.arenaGamesPlayed = finite(point.arenaGamesPlayed)
        ? point.arenaGamesPlayed
        : null;
    }
  }

  return [...buckets.entries()]
    .sort(([left], [right]) => left - right)
    .map(([, acc]) => ({
      game: Math.min(acc.end, acc.maxGame),
      games: acc.games,
      policyLoss: mean(acc.policySum, acc.policyCount),
      valueLoss: mean(acc.valueSum, acc.valueCount),
      totalLoss: mean(acc.totalSum, acc.totalCount),
      valPolicyLoss: mean(acc.valPolicySum, acc.valPolicyCount),
      valValueLoss: mean(acc.valValueSum, acc.valValueCount),
      valTotalLoss: mean(acc.valTotalSum, acc.valTotalCount),
      evalWinRate: mean(acc.evalSum, acc.evalCount),
      avgLength: mean(acc.lengthSum, acc.lengthCount),
      arenaScore: acc.arenaScore,
      arenaGamesPlayed: acc.arenaGamesPlayed,
    }));
}
