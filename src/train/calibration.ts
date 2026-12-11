export const CALIBRATION_BINS = 5;

/** One bucket of predicted values, with the outcomes seen there. */
export interface CalibrationBin {
  count: number;
  predictedSum: number;
  outcomeSum: number;
}

export function emptyCalibration(): CalibrationBin[] {
  return Array.from({ length: CALIBRATION_BINS }, () => ({
    count: 0,
    predictedSum: 0,
    outcomeSum: 0,
  }));
}

/** Groups predictions (-1..1) against outcomes (-1..1, or 0 for a draw). */
export function calibratePositions(predictions: number[], outcomes: number[]): CalibrationBin[] {
  const bins = emptyCalibration();
  const length = Math.min(predictions.length, outcomes.length);

  for (let index = 0; index < length; index += 1) {
    const prediction = Math.max(-1, Math.min(1, predictions[index]));
    const outcome = Math.max(-1, Math.min(1, outcomes[index]));
    const bucket = Math.min(
      CALIBRATION_BINS - 1,
      Math.max(0, Math.floor(((prediction + 1) / 2) * CALIBRATION_BINS)),
    );
    bins[bucket].count += 1;
    bins[bucket].predictedSum += prediction;
    bins[bucket].outcomeSum += outcome;
  }

  return bins;
}

export interface CalibrationPoint {
  index: number;
  label: string;
  count: number;
  predicted: number;
  actual: number;
}

export function binLabel(index: number): string {
  const width = 2 / CALIBRATION_BINS;
  const from = -1 + index * width;
  return `${from.toFixed(1)}…${(from + width).toFixed(1)}`;
}

/** Empty bins are left out; each kept bin gets its mean prediction and result. */
export function calibrationPoints(bins: CalibrationBin[]): CalibrationPoint[] {
  const points: CalibrationPoint[] = [];
  bins.forEach((bin, index) => {
    if (bin.count <= 0) return;
    points.push({
      index,
      label: binLabel(index),
      count: bin.count,
      predicted: bin.predictedSum / bin.count,
      actual: bin.outcomeSum / bin.count,
    });
  });
  return points;
}

export function calibrationTotal(bins: CalibrationBin[]): number {
  return bins.reduce((sum, bin) => sum + bin.count, 0);
}

/** Mean gap between the prediction and the result, in the -1..1 unit. */
export function calibrationError(bins: CalibrationBin[]): number | null {
  let total = 0;
  let weighted = 0;
  for (const bin of bins) {
    if (bin.count <= 0) continue;
    const predicted = bin.predictedSum / bin.count;
    const actual = bin.outcomeSum / bin.count;
    weighted += Math.abs(actual - predicted) * bin.count;
    total += bin.count;
  }
  if (total === 0) return null;
  return weighted / total;
}
