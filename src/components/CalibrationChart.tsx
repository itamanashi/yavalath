import { calibrationPoints, type CalibrationBin } from '../train/calibration';

const DECIMAL = new Intl.NumberFormat('fr-FR', {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

interface CalibrationChartProps {
  bins: CalibrationBin[];
  emptyText: string;
  ariaLabel: string;
}

export default function CalibrationChart({ bins, emptyText, ariaLabel }: CalibrationChartProps) {
  const points = calibrationPoints(bins);

  if (points.length === 0) {
    return (
      <div className="calibration-chart is-empty">
        <p className="live-chart-empty">{emptyText}</p>
      </div>
    );
  }

  const coordinates = points.map((point) => ({
    ...point,
    x: (point.predicted + 1) * 50,
    y: (1 - point.actual) * 50,
  }));

  return (
    <div className="calibration-chart">
      <svg className="calibration-svg" viewBox="-10 -4 120 116" role="img" aria-label={ariaLabel}>
        <g className="live-chart-grid" aria-hidden="true">
          <line x1="0" y1="25" x2="100" y2="25" vectorEffect="non-scaling-stroke" />
          <line x1="0" y1="50" x2="100" y2="50" vectorEffect="non-scaling-stroke" />
          <line x1="0" y1="75" x2="100" y2="75" vectorEffect="non-scaling-stroke" />
          <line className="is-tick" x1="25" y1="0" x2="25" y2="100" vectorEffect="non-scaling-stroke" />
          <line className="is-tick" x1="50" y1="0" x2="50" y2="100" vectorEffect="non-scaling-stroke" />
          <line className="is-tick" x1="75" y1="0" x2="75" y2="100" vectorEffect="non-scaling-stroke" />
        </g>
        <line
          className="calibration-diagonal"
          x1="0"
          y1="100"
          x2="100"
          y2="0"
          vectorEffect="non-scaling-stroke"
        />
        <polyline
          className="calibration-line"
          points={coordinates.map((point) => `${point.x.toFixed(2)},${point.y.toFixed(2)}`).join(' ')}
          fill="none"
          vectorEffect="non-scaling-stroke"
        />
        {coordinates.map((point) => (
          <circle key={point.index} className="calibration-dot" cx={point.x} cy={point.y} r="2.4">
            <title>
              {`Prédit ${point.label} · ${point.count} positions · prédiction ${DECIMAL.format(
                point.predicted,
              )} · réel ${DECIMAL.format(point.actual)}`}
            </title>
          </circle>
        ))}
        <g className="calibration-label">
          <text x="-2" y="2" textAnchor="end">
            +1
          </text>
          <text x="-2" y="51" textAnchor="end">
            0
          </text>
          <text x="-2" y="101" textAnchor="end">
            −1
          </text>
          <text x="0" y="108">
            −1
          </text>
          <text x="50" y="108" textAnchor="middle">
            0
          </text>
          <text x="100" y="108" textAnchor="end">
            +1
          </text>
        </g>
      </svg>
      <p className="heatmap-note">Horizontal : valeur prédite. Vertical : résultat réel.</p>
    </div>
  );
}
