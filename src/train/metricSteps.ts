import type { TrainingPoint } from './types';

/** Number of games grouped into one displayed average. */
export const METRIC_STEP = 100;

/**
 * Smoothing share for the percentage charts: 5 % of the run in steps.
 * The curve then reads like the loss curve, not one noisy block of 100 games.
 */
export const SMOOTH_SHARE = 0.05;

/** A short run keeps at least this many steps in the window. */
export const SMOOTH_MIN_STEPS = 5;

/** Number of steps in the rolling window for a run of that many steps. */
export function smoothWindow(steps: number): number {
  return Math.max(SMOOTH_MIN_STEPS, Math.round(steps * SMOOTH_SHARE));
}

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
  validationGame: number | null;
  evalWinRate: number | null;
  avgLength: number | null;
  arenaScore: number | null;
  arenaGamesPlayed: number | null;
  arenaElo: number | null;
  referenceElo: number | null;
  line3Rate: number | null;
  line3VoluntaryRate: number | null;
  blackRate: number | null;
  blueRate: number | null;
  vndDrawRate: number | null;
  firstRate: number | null;
  secondRate: number | null;
  firstDrawRate: number | null;
  policyEntropy: number | null;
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
  validationGame: number | null;
  evalSum: number;
  evalCount: number;
  lengthSum: number;
  lengthCount: number;
  arenaScore: number | null;
  arenaGamesPlayed: number | null;
  arenaElo: number | null;
  referenceElo: number | null;
  line3Sum: number;
  line3Count: number;
  line3VoluntarySum: number;
  line3VoluntaryCount: number;
  blackWins: number;
  blueWins: number;
  vndDraws: number;
  firstWins: number;
  secondWins: number;
  firstDraws: number;
  entropySum: number;
  entropyCount: number;
}

function finite(value: number | null | undefined): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function mean(sum: number, count: number): number | null {
  return count > 0 ? sum / count : null;
}

function share(count: number, total: number): number | null {
  return total > 0 ? count / total : null;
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

/**
 * Trailing moving average of one metric, oldest step first. Each point is the
 * mean of the step and the steps before it inside the window, so noisy shares
 * (wins, losses) read as smoothly as the loss curve.
 */
export function smoothMetric(
  steps: MetricStep[],
  read: (step: MetricStep) => number | null,
): Array<{ x: number; y: number }> {
  const window = smoothWindow(steps.length);
  const values = steps.map(read);
  const points: Array<{ x: number; y: number }> = [];

  for (let index = 0; index < steps.length; index += 1) {
    const from = Math.max(0, index - window + 1);
    let sum = 0;
    let count = 0;
    for (let cursor = from; cursor <= index; cursor += 1) {
      const value = values[cursor];
      if (!finite(value)) continue;
      sum += value;
      count += 1;
    }
    if (count > 0) points.push({ x: steps[index].game, y: sum / count });
  }
  return points;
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
        validationGame: null,
        evalSum: 0,
        evalCount: 0,
        lengthSum: 0,
        lengthCount: 0,
        arenaScore: null,
        arenaGamesPlayed: null,
        arenaElo: null,
        referenceElo: null,
        line3Sum: 0,
        line3Count: 0,
        line3VoluntarySum: 0,
        line3VoluntaryCount: 0,
        blackWins: 0,
        blueWins: 0,
        vndDraws: 0,
        firstWins: 0,
        secondWins: 0,
        firstDraws: 0,
        entropySum: 0,
        entropyCount: 0,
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
    if (finite(point.validationGame)) acc.validationGame = point.validationGame;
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
    if (finite(point.arenaElo)) {
      acc.arenaElo = point.arenaElo;
      acc.referenceElo = finite(point.referenceElo) ? point.referenceElo : null;
    }
    if (finite(point.line3Loss)) {
      acc.line3Sum += point.line3Loss;
      acc.line3Count += 1;
    }
    if (finite(point.line3Voluntary)) {
      acc.line3VoluntarySum += point.line3Voluntary;
      acc.line3VoluntaryCount += 1;
    }
    if (point.result === 1) acc.blackWins += 1;
    else if (point.result === 2) acc.blueWins += 1;
    else if (point.result === 0) acc.vndDraws += 1;
    if (point.firstPlayerResult === 1) acc.firstWins += 1;
    else if (point.firstPlayerResult === -1) acc.secondWins += 1;
    else if (point.firstPlayerResult === 0) acc.firstDraws += 1;
    if (finite(point.policyEntropy)) {
      acc.entropySum += point.policyEntropy;
      acc.entropyCount += 1;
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
      validationGame: acc.validationGame,
      evalWinRate: mean(acc.evalSum, acc.evalCount),
      avgLength: mean(acc.lengthSum, acc.lengthCount),
      arenaScore: acc.arenaScore,
      arenaGamesPlayed: acc.arenaGamesPlayed,
      arenaElo: acc.arenaElo,
      referenceElo: acc.referenceElo,
      line3Rate: mean(acc.line3Sum, acc.line3Count),
      line3VoluntaryRate: mean(acc.line3VoluntarySum, acc.line3VoluntaryCount),
      blackRate: share(acc.blackWins, acc.blackWins + acc.blueWins + acc.vndDraws),
      blueRate: share(acc.blueWins, acc.blackWins + acc.blueWins + acc.vndDraws),
      vndDrawRate: share(acc.vndDraws, acc.blackWins + acc.blueWins + acc.vndDraws),
      firstRate: share(acc.firstWins, acc.firstWins + acc.secondWins + acc.firstDraws),
      secondRate: share(acc.secondWins, acc.firstWins + acc.secondWins + acc.firstDraws),
      firstDrawRate: share(acc.firstDraws, acc.firstWins + acc.secondWins + acc.firstDraws),
      policyEntropy: mean(acc.entropySum, acc.entropyCount),
    }));
}
