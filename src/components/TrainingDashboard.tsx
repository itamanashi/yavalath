import { useEffect, useState } from 'react';
import type { TrainerController } from '../train/useTrainer';
import type { TrainerStatus } from '../train/types';
import { buildTimeAxis } from '../train/timeAxis';
import { buildTrainingReport, copyText } from '../train/report';
import { TRAINING_CONFIG } from '../train/config';
import {
  METRIC_STEP,
  SMOOTH_MIN_STEPS,
  SMOOTH_SHARE,
  buildMetricSteps,
  latestMetricStep,
  smoothMetric,
} from '../train/metricSteps';
import LiveChart, { type ChartSeries } from './LiveChart';
import EloBars, { type EloBarPoint } from './EloBars';
import CellHeatmap from './CellHeatmap';
import StackedResultBars, { type ResultBarPoint } from './StackedResultBars';
import CalibrationChart from './CalibrationChart';
import { calibrationError, calibrationTotal } from '../train/calibration';
import { buildEloHistory } from '../train/elo';
import { buildAdvice } from '../train/recommend';

const NUMBER = new Intl.NumberFormat('fr-FR');
const DECIMAL = new Intl.NumberFormat('fr-FR', {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});
const ONE_DECIMAL = new Intl.NumberFormat('fr-FR', { maximumFractionDigits: 1 });
const PERCENT = new Intl.NumberFormat('fr-FR', { style: 'percent', maximumFractionDigits: 0 });
const PERCENT_ONE = new Intl.NumberFormat('fr-FR', {
  style: 'percent',
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});

const SMOOTH_NOTE = `Moyenne glissante sur ${SMOOTH_SHARE * 100} % du run (au moins ${SMOOTH_MIN_STEPS} pas de ${METRIC_STEP} parties).`;

const STATUS_LABEL: Record<TrainerStatus, string> = {
  idle: 'Prêt',
  running: 'En cours',
  pausing: 'Pause…',
  paused: 'En pause',
};

function lossText(value: number | null): string {
  return value === null ? '—' : DECIMAL.format(value);
}

function percentText(value: number | null): string {
  return value === null ? '—' : PERCENT.format(value);
}

function percentOneText(value: number | null): string {
  return value === null ? '—' : PERCENT_ONE.format(value);
}

function pointsText(value: number | null): string {
  if (value === null) return '—';
  return `${value >= 0 ? '+' : ''}${ONE_DECIMAL.format(value * 100)} pts`;
}

/**
 * The first 100-game average covers games 1–100, but its point sits at game
 * 100. Extend it back to the left edge so the chart does not start with a
 * blank band, mostly visible on short runs.
 */
function withStart(points: Array<{ x: number; y: number }>): Array<{ x: number; y: number }> {
  if (points.length === 0 || points[0].x <= 0) return points;
  return [{ x: 0, y: points[0].y }, ...points];
}

/** Last value of a series, or null when it is still empty. */
function lastY(points: Array<{ x: number; y: number }>): number | null {
  return points.length > 0 ? points[points.length - 1].y : null;
}

type CopyState = 'idle' | 'copied' | 'error';

interface TrainingDashboardProps {
  trainer: TrainerController;
}

export default function TrainingDashboard({ trainer }: TrainingDashboardProps) {
  const { metrics, points, status, recent, speed, checkpoint } = trainer;
  const [copyState, setCopyState] = useState<CopyState>('idle');
  const busy = status === 'running' || status === 'pausing';
  const actionLabel =
    status === 'pausing'
      ? 'Pause…'
      : status === 'running'
        ? 'Mettre en pause'
        : status === 'paused'
          ? 'Reprendre'
          : 'Démarrer';

  useEffect(() => {
    if (copyState === 'idle') return;
    const timer = window.setTimeout(() => setCopyState('idle'), 2600);
    return () => window.clearTimeout(timer);
  }, [copyState]);

  async function handleCopy() {
    const report = buildTrainingReport({
      metrics,
      points,
      recent,
      speed,
      status,
      checkpoint,
    });
    const copied = await copyText(report);
    setCopyState(copied ? 'copied' : 'error');
  }

  const axis = buildTimeAxis(metrics.games);
  const maxGame = Math.max(1, metrics.games);
  const metricSteps = buildMetricSteps(points);
  const lastLoss = latestMetricStep(
    metricSteps,
    (step) => step.policyLoss !== null && step.valueLoss !== null,
  );
  const policyLoss = lastLoss?.policyLoss ?? null;
  const valueLoss = lastLoss?.valueLoss ?? null;
  const totalLoss = lastLoss?.totalLoss ?? null;
  const lastValidation = latestMetricStep(
    metricSteps,
    (step) =>
      step.valPolicyLoss !== null &&
      step.valValueLoss !== null &&
      step.validationGame === metrics.validationGame,
  );
  const valPolicyLoss = lastValidation?.valPolicyLoss ?? null;
  const valValueLoss = lastValidation?.valValueLoss ?? null;

  const lossSteps = metricSteps.filter(
    (step) => step.policyLoss !== null && step.valueLoss !== null,
  );

  let maxLoss = 0.5;
  for (const step of lossSteps) {
    maxLoss = Math.max(
      maxLoss,
      step.policyLoss as number,
      step.valueLoss as number,
      step.valPolicyLoss ?? 0,
      step.valValueLoss ?? 0,
    );
  }
  const lossMax = Math.max(0.5, Math.ceil(maxLoss * 1.15 * 2) / 2);

  const policySeries: ChartSeries = {
    id: 'policy',
    color: '#0a84ff',
    points: withStart(
      lossSteps.map((step) => ({ x: step.game, y: step.policyLoss as number })),
    ),
  };
  const valueSeries: ChartSeries = {
    id: 'value',
    color: '#c26a00',
    points: withStart(
      lossSteps.map((step) => ({ x: step.game, y: step.valueLoss as number })),
    ),
  };
  const valPolicySeries: ChartSeries = {
    id: 'val-policy',
    color: '#8e8e93',
    dash: true,
    points: lossSteps
      .filter(
        (step) =>
          step.valPolicyLoss !== null && step.validationGame === metrics.validationGame,
      )
      .map((step) => ({ x: step.game, y: step.valPolicyLoss as number })),
  };
  const valValueSeries: ChartSeries = {
    id: 'val-value',
    color: '#8e8e93',
    dash: true,
    points: lossSteps
      .filter(
        (step) =>
          step.valValueLoss !== null && step.validationGame === metrics.validationGame,
      )
      .map((step) => ({ x: step.game, y: step.valValueLoss as number })),
  };

  const validationMarkers: Array<{ x: number; label: string }> = [];
  let lastValidationGame: number | null = null;
  for (const step of metricSteps) {
    if (step.validationGame !== null && step.validationGame !== lastValidationGame) {
      validationMarkers.push({
        x: step.game,
        label: `Validation : parties de la partie ${step.validationGame}`,
      });
      lastValidationGame = step.validationGame;
    }
  }

  const rateSeries: ChartSeries = {
    id: 'rate',
    color: '#15803d',
    fill: true,
    points: smoothMetric(metricSteps, (step) => step.evalWinRate),
  };

  const lengthSeries: ChartSeries = {
    id: 'length',
    color: '#0f7c90',
    fill: true,
    points: withStart(smoothMetric(metricSteps, (step) => step.avgLength)),
  };

  const arenaPoints = metricSteps
    .filter((step) => step.arenaScore !== null && Number.isFinite(step.arenaScore))
    .map((step) => ({ x: step.game, y: step.arenaScore as number }));
  const arenaSeries: ChartSeries = {
    id: 'arena',
    color: '#6e56cf',
    points: arenaPoints,
  };
  const arenaPromotions = metrics.arenaPromotions;
  const arenaReferenceGame = metrics.arenaScoreReferenceGame ?? metrics.referenceGame;
  const arenaTone =
    metrics.arenaScore === null || metrics.arenaScore === 0.5
      ? ''
      : metrics.arenaScore > 0.5
        ? ' is-green'
        : ' is-red';
  const arenaEmptyText =
    metrics.referenceGame === null
      ? `La version de référence sera choisie après ${TRAINING_CONFIG.arenaEvery} parties.`
      : metrics.arenaScore !== null
        ? `Dernier match : ${percentText(metrics.arenaScore)} sur ${metrics.arenaGamesPlayed ?? 0} parties ; la courbe se remplit au prochain match.`
        : 'Le premier score arrive à la prochaine évaluation.';

  const vndTotal = metrics.blackWins + metrics.blueWins + metrics.draws;
  const blackRate = vndTotal > 0 ? metrics.blackWins / vndTotal : null;
  const blueRate = vndTotal > 0 ? metrics.blueWins / vndTotal : null;
  const vndDrawRate = vndTotal > 0 ? metrics.draws / vndTotal : null;

  const firstGames = metrics.firstPlayerGames;
  const firstWins = metrics.firstPlayerWins;
  const secondWins = Math.max(0, firstGames - firstWins - metrics.draws);
  const firstRate = firstGames > 0 ? firstWins / firstGames : null;
  const secondRate = firstGames > 0 ? secondWins / firstGames : null;
  const firstDrawRate = firstGames > 0 ? metrics.draws / firstGames : null;
  const firstAdvantage =
    firstRate !== null && secondRate !== null ? firstRate - secondRate : null;

  const line3RecentRate =
    metrics.line3RecentGames > 0 ? metrics.line3RecentLosses / metrics.line3RecentGames : null;
  const line3RecentVoluntaryRate =
    metrics.line3RecentLosses > 0
      ? metrics.line3VoluntaryRecentLosses / metrics.line3RecentLosses
      : null;
  const line3Series: ChartSeries = {
    id: 'line3',
    color: '#b42318',
    fill: true,
    points: smoothMetric(metricSteps, (step) => step.line3Rate),
  };
  const line3VoluntarySeries: ChartSeries = {
    id: 'line3-voluntary',
    color: '#8e8e93',
    dash: true,
    points: smoothMetric(metricSteps, (step) => step.line3VoluntaryRate),
  };
  const cellMovesTotal = (metrics.cellMoves ?? []).reduce((sum, value) => sum + value, 0);
  const cellLossesTotal = (metrics.cellLosses ?? []).reduce((sum, value) => sum + value, 0);
  const cellRate = cellMovesTotal > 0 ? cellLossesTotal / cellMovesTotal : null;

  const blackCurve = smoothMetric(metricSteps, (step) => step.blackRate);
  const blueCurve = smoothMetric(metricSteps, (step) => step.blueRate);
  const drawCurve = smoothMetric(metricSteps, (step) => step.vndDrawRate);
  const resultBars: ResultBarPoint[] = blackCurve.map((point, index) => ({
    x: point.x,
    blackRate: point.y,
    blueRate: blueCurve[index].y,
    drawRate: drawCurve[index].y,
  }));

  // Mean lead of the first player since the start: (first wins - second wins)
  // divided by every game played up to that point. It ends on the overall
  // advantage shown in the summary card.
  const advantageCurve: Array<{ x: number; y: number }> = [];
  let advantageWins = 0;
  let advantageLosses = 0;
  let advantageGames = 0;
  for (const step of metricSteps) {
    if (step.firstRate === null || step.secondRate === null) continue;
    advantageWins += step.firstRate * step.games;
    advantageLosses += step.secondRate * step.games;
    advantageGames += step.games;
    advantageCurve.push({
      x: step.game,
      y: (advantageWins - advantageLosses) / advantageGames,
    });
  }
  const advantageSeries: ChartSeries = {
    id: 'first-advantage',
    color: '#15803d',
    points: advantageCurve,
  };
  const lastAdvantage = lastY(advantageCurve);
  // The first 1 000 games have too few samples: they would set a huge scale.
  const advantageWindow = advantageCurve.filter((point) => point.x >= 1_000);
  const maxAdvantage = (advantageWindow.length > 0 ? advantageWindow : advantageCurve).reduce(
    (max, point) => Math.max(max, Math.abs(point.y)),
    0,
  );
  const advantageBound = Math.min(
    0.4,
    Math.max(0.1, Math.ceil(maxAdvantage * 1.15 * 10) / 10),
  );
  const advantageLabels: [string, string, string] = [
    `+${Math.round(advantageBound * 100)} pts`,
    '0',
    `−${Math.round(advantageBound * 100)} pts`,
  ];

  const entropySeries: ChartSeries = {
    id: 'entropy',
    color: '#7c3aed',
    fill: true,
    points: smoothMetric(metricSteps, (step) => step.policyEntropy),
  };
  const smoothEntropy = lastY(entropySeries.points);
  const maxEntropy = entropySeries.points.reduce((max, point) => Math.max(max, point.y), 0);
  const entropyMax = Math.max(1, Math.ceil(maxEntropy * 1.15 * 2) / 2);

  const smoothRate = lastY(rateSeries.points);
  const smoothLength = lastY(lengthSeries.points);
  const smoothLine3 = lastY(line3Series.points);
  const smoothDraw = lastY(drawCurve);

  const calibrationBins = metrics.valueBins ?? [];
  const calibrationCount = calibrationTotal(calibrationBins);
  const calibrationGap = calibrationError(calibrationBins);

  const reconstructedElo = buildEloHistory(
    metricSteps,
    metrics.arenaPromotions,
    TRAINING_CONFIG.arenaInitialElo,
  );
  const eloPoints: EloBarPoint[] = reconstructedElo.map((point) => {
    const step = metricSteps.find((item) => item.game === point.x);
    return step && step.arenaElo !== null
      ? {
          x: point.x,
          elo: step.arenaElo,
          reference: step.referenceElo ?? point.reference,
        }
      : point;
  });
  if (metrics.arenaElo !== null && metrics.games > 0) {
    const last = eloPoints[eloPoints.length - 1];
    if (!last || last.x !== metrics.games) {
      eloPoints.push({
        x: metrics.games,
        elo: metrics.arenaElo,
        reference: metrics.referenceElo,
      });
    }
  }
  const eloValues = eloPoints.map((point) => point.elo);
  const eloMin = Math.min(metrics.referenceElo, ...eloValues);
  const eloMax = Math.max(metrics.referenceElo, ...eloValues);
  const eloPadding = Math.max(20, Math.round((eloMax - eloMin) * 0.15));
  const eloYMin = Math.floor((eloMin - eloPadding) / 50) * 50;
  const eloYMax = Math.ceil((eloMax + eloPadding) / 50) * 50;
  const eloYLabels: [string, string, string] = [
    NUMBER.format(eloYMax),
    NUMBER.format(Math.round((eloYMax + eloYMin) / 2)),
    NUMBER.format(eloYMin),
  ];
  const eloTone =
    metrics.arenaElo === null
      ? ''
      : metrics.arenaElo >= metrics.referenceElo
        ? ' is-green'
        : ' is-red';
  const eloEmptyText = `Le premier match d’arène arrive après ${NUMBER.format(
    TRAINING_CONFIG.arenaEvery * 2,
  )} parties.`;

  const totalLossCurve = smoothMetric(lossSteps, (step) => step.totalLoss);
  const lossEarlier =
    totalLossCurve[
      Math.max(0, totalLossCurve.length - 1 - Math.round(totalLossCurve.length * 0.1))
    ];
  const eloBefore =
    eloPoints.length > 3 ? eloPoints[Math.max(0, eloPoints.length - 11)].elo : null;
  const advice = buildAdvice({
    games: metrics.games,
    botRate: smoothRate,
    loss: lastY(totalLossCurve),
    lossBefore: lossEarlier?.y ?? null,
    elo: metrics.arenaElo,
    eloBefore,
  });

  const nextEvalGame =
    Math.ceil((metrics.games + 1) / TRAINING_CONFIG.evalEvery) * TRAINING_CONFIG.evalEvery;
  const copyLabel =
    copyState === 'copied'
      ? 'Rapport copié'
      : copyState === 'error'
        ? 'Copie impossible'
        : 'Copier le rapport';

  return (
    <div className="train-dash">
      <div className="train-dash-head">
        <div className="train-dash-title">
          <p className="eyebrow">Méthode AlphaZero · Leela Chess Zero</p>
          <h2>L’IA apprend en jouant</h2>
          <p className="train-intro">
            Elle joue contre elle-même, puis corrige son réseau. Aucune stratégie n’est
            programmée.
          </p>
        </div>
        <div className="train-head-actions">
          <button
            type="button"
            className={`train-report${copyState === 'copied' ? ' is-copied' : ''}${
              copyState === 'error' ? ' is-error' : ''
            }`}
            onClick={handleCopy}
            aria-live="polite"
          >
            {copyLabel}
          </button>
          <span className={`train-badge is-${status}`}>
            <i aria-hidden="true" />
            {STATUS_LABEL[status]}
          </span>
          <button
            type="button"
            className="btn btn-primary train-cta"
            onClick={busy ? trainer.pause : trainer.start}
            disabled={status === 'pausing'}
          >
            {actionLabel}
          </button>
        </div>
      </div>

      <div className="train-stats">
        <div className="train-stat">
          <span className="train-stat-label">Parties</span>
          <strong>{NUMBER.format(metrics.games)}</strong>
          <span className="train-stat-sub">
            Noir {metrics.blackWins} · Bleu {metrics.blueWins} · Nuls {metrics.draws} · 1er{' '}
            {metrics.firstPlayerGames > 0
              ? `${metrics.firstPlayerWins}/${metrics.firstPlayerGames}`
              : '—'}
          </span>
        </div>
        <div className="train-stat">
          <span className="train-stat-label">Positions</span>
          <strong>{NUMBER.format(metrics.positions)}</strong>
          <span className="train-stat-sub">en mémoire</span>
        </div>
        <div className="train-stat">
          <span className="train-stat-label">Perte totale</span>
          <strong>{lossText(totalLoss)}</strong>
          <span className="train-stat-sub">
            Politique {lossText(policyLoss)} · Valeur {lossText(valueLoss)} · pas de{' '}
            {METRIC_STEP}
          </span>
        </div>
        <div className="train-stat">
          <span className="train-stat-label">Niveau</span>
          <strong className={metrics.arenaElo !== null ? 'is-accent' : undefined}>
            {metrics.arenaElo === null ? '—' : NUMBER.format(metrics.arenaElo)}
          </strong>
          <span className="train-stat-sub">
            Elo · arène · référence {NUMBER.format(metrics.referenceElo)}
          </span>
        </div>
      </div>

      <section className={`train-advice is-${advice.kind}`} aria-labelledby="advice-title">
        <div className="train-advice-main">
          <p className="eyebrow">Recommandation</p>
          <h3 id="advice-title">{advice.title}</h3>
          <p className="train-advice-reason">{advice.reason}</p>
        </div>
        <ul className="train-advice-signals">
          {advice.signals.map((signal) => (
            <li key={signal}>{signal}</li>
          ))}
        </ul>
        <p className="train-advice-note">Repère automatique, pas une garantie.</p>
      </section>

      <section className="chart-card chart-card--loss" aria-labelledby="loss-title">
        <div className="chart-card-head">
          <div>
            <h3 id="loss-title">Perte du modèle</h3>
            <p>
              Moyenne par pas de {METRIC_STEP} parties, depuis la partie 0. Les lignes grises
              pointillées sont la validation, sur des positions de parties séparées, figées à la
              partie{' '}
              {metrics.validationGame ?? TRAINING_CONFIG.validationStartGame} et renouvelées
              tous les {TRAINING_CONFIG.validationRefreshEvery} parties.
            </p>
          </div>
          <div className="chart-legend">
            <span>
              <i style={{ background: '#0a84ff' }} aria-hidden="true" />
              Politique <b>{lossText(policyLoss)}</b>
            </span>
            <span>
              <i style={{ background: '#c26a00' }} aria-hidden="true" />
              Valeur <b>{lossText(valueLoss)}</b>
            </span>
            <span>
              <i className="is-dashed" aria-hidden="true" />
              Validation <b>pol. {lossText(valPolicyLoss)}</b> ·{' '}
              <b>val. {lossText(valValueLoss)}</b>
            </span>
          </div>
        </div>

                  <LiveChart
            className="live-chart--loss"
            series={[policySeries, valueSeries, valPolicySeries, valValueSeries]}
            xMin={0}
            xMax={maxGame}
            xMap={axis.map}
            xTicks={axis.ticks}
            yMin={0}
            yMax={lossMax}
            yLabels={[ONE_DECIMAL.format(lossMax), ONE_DECIMAL.format(lossMax / 2), '0']}
            markers={validationMarkers}
            emptyText="La perte apparaît après les premières parties d’entraînement."
            ariaLabel={`Courbe des pertes moyennes par pas de ${METRIC_STEP} parties, depuis la partie zéro. Les lignes pointillées grises sont la validation sur des positions figées ; les traits verticaux marquent les renouvellements.`}
          />
      </section>

      <div className="chart-grid chart-grid--results">
        <section
          className="chart-card chart-card--small chart-card--vnd"
          aria-labelledby="vnd-title"
        >
          <div className="chart-card-head">
            <div>
              <h3 id="vnd-title">Résultats VND</h3>
              <p>Noir, Bleu, nuls sur toutes les parties.</p>
            </div>
            <strong className="chart-current">Nuls {percentText(vndDrawRate)}</strong>
          </div>
          <div
            className="vnd-bar"
            role="img"
            aria-label={`Répartition des résultats : Noir ${percentText(
              blackRate,
            )}, Bleu ${percentText(blueRate)}, nuls ${percentText(vndDrawRate)}.`}
          >
            <span className="is-black" style={{ width: `${(blackRate ?? 0) * 100}%` }} />
            <span className="is-blue" style={{ width: `${(blueRate ?? 0) * 100}%` }} />
            <span className="is-draw" style={{ width: `${(vndDrawRate ?? 0) * 100}%` }} />
          </div>
          <div className="vnd-legend">
            <span>
              <i className="is-black" aria-hidden="true" /> Noir{' '}
              <b>{NUMBER.format(metrics.blackWins)}</b> · {percentText(blackRate)}
            </span>
            <span>
              <i className="is-blue" aria-hidden="true" /> Bleu{' '}
              <b>{NUMBER.format(metrics.blueWins)}</b> · {percentText(blueRate)}
            </span>
            <span>
              <i className="is-draw" aria-hidden="true" /> Nuls{' '}
              <b>{NUMBER.format(metrics.draws)}</b> · {percentText(vndDrawRate)}
            </span>
          </div>
          <p className="vnd-note">V = victoire Noir · D = victoire Bleu · N = nul.</p>
        </section>

        <section
          className="chart-card chart-card--small chart-card--first"
          aria-labelledby="first-title"
        >
          <div className="chart-card-head">
            <div>
              <h3 id="first-title">Avantage du premier joueur</h3>
              <p>Winrate du premier joueur contre le deuxième, sur toutes les parties.</p>
            </div>
            <strong className="chart-current is-green">{percentOneText(firstRate)}</strong>
          </div>
          <div
            className="first-bar"
            role="img"
            aria-label={`Répartition : premier joueur ${percentOneText(
              firstRate,
            )}, deuxième joueur ${percentOneText(secondRate)}, nuls ${percentOneText(
              firstDrawRate,
            )}.`}
          >
            <span className="is-first" style={{ width: `${(firstRate ?? 0) * 100}%` }} />
            <span className="is-second" style={{ width: `${(secondRate ?? 0) * 100}%` }} />
            <span className="is-draw" style={{ width: `${(firstDrawRate ?? 0) * 100}%` }} />
          </div>
          <div className="vnd-legend first-legend">
            <span>
              <i className="is-first" aria-hidden="true" /> 1er{' '}
              <b>{percentOneText(firstRate)}</b>
            </span>
            <span>
              <i className="is-second" aria-hidden="true" /> 2e{' '}
              <b>{percentOneText(secondRate)}</b>
            </span>
            <span>
              <i className="is-draw" aria-hidden="true" /> Nuls{' '}
              <b>{percentOneText(firstDrawRate)}</b>
            </span>
          </div>
          <p className="first-advantage">
            Avantage :{' '}
            <b>
              {firstAdvantage === null
                ? '—'
                : `${firstAdvantage >= 0 ? '+' : ''}${ONE_DECIMAL.format(
                    firstAdvantage * 100,
                  )} pts`}
            </b>{' '}
            · nuls {percentOneText(firstDrawRate)}
          </p>
        </section>
      </div>

      <div className="chart-grid chart-grid--results">
        <section className="chart-card chart-card--small" aria-labelledby="vnd-time-title">
          <div className="chart-card-head">
            <div>
              <h3 id="vnd-time-title">Résultats VND dans le temps</h3>
              <p>
                Part de Noir, de nuls et de Bleu par pas de {METRIC_STEP} parties.{' '}
                {SMOOTH_NOTE}
              </p>
            </div>
            <strong className="chart-current">Nuls {percentOneText(smoothDraw)}</strong>
          </div>
          <StackedResultBars
            points={resultBars}
            xMin={0}
            xMax={maxGame}
            xMap={axis.map}
            xTicks={axis.ticks}
            emptyText="La courbe commence avec la première partie."
            ariaLabel={`Part de victoires Noir, de nuls et de Bleu par pas de ${METRIC_STEP} parties, en barres empilées de 0 à 100 %.`}
          />
          <div className="chart-legend vnd-time-legend">
            <span>
              <i style={{ background: '#1c1c1e' }} aria-hidden="true" /> Noir
            </span>
            <span>
              <i style={{ background: '#c7c7cc' }} aria-hidden="true" /> Nuls
            </span>
            <span>
              <i style={{ background: '#0a84ff' }} aria-hidden="true" /> Bleu
            </span>
          </div>
        </section>

        <section className="chart-card chart-card--small" aria-labelledby="first-time-title">
          <div className="chart-card-head">
            <div>
              <h3 id="first-time-title">Avantage du 1er dans le temps</h3>
              <p>
                Avance du 1er sur le 2e, en points. Chaque point est la moyenne de toutes les
                parties depuis le début. 0 = égalité.
              </p>
            </div>
            <strong className="chart-current is-green">
              {pointsText(lastAdvantage)}
            </strong>
          </div>
          <LiveChart
            series={[advantageSeries]}
            xMin={0}
            xMax={maxGame}
            xMap={axis.map}
            xTicks={axis.ticks}
            yMin={-advantageBound}
            yMax={advantageBound}
            yLabels={advantageLabels}
            baseline={0}
            emptyText="La courbe commence avec la première partie."
            ariaLabel="Avance moyenne du premier joueur sur le deuxième depuis le début, en points. La ligne pointillée marque zéro."
          />
          <p className="heatmap-note">
            Moyenne sur toutes les parties jusqu’à ce point. Vert au-dessus de 0 : le 1er gagne
            plus souvent.
          </p>
        </section>
      </div>

      <div className="chart-grid chart-grid--squares">
        <section className="chart-card chart-card--small" aria-labelledby="calibration-title">
          <div className="chart-card-head">
            <div>
              <h3 id="calibration-title">Calibration de la valeur</h3>
              <p>
                Valeur prédite contre résultat réel, par tranche. La diagonale pointillée est
                la perfection.
              </p>
            </div>
            <strong className="chart-current">
              {calibrationGap === null
                ? '—'
                : `${ONE_DECIMAL.format(calibrationGap * 100)} pts`}
            </strong>
          </div>
          <CalibrationChart
            bins={calibrationBins}
            emptyText="La courbe se remplit à partir des prochaines parties."
            ariaLabel={`Calibration de la valeur sur ${NUMBER.format(
              calibrationCount,
            )} positions. Chaque point compare la valeur prédite et le résultat réel ; la diagonale est la perfection.`}
          />
        </section>

        <section className="chart-card chart-card--heatmap" aria-labelledby="heatmap-title">
          <div className="chart-card-head">
            <div>
              <h3 id="heatmap-title">Où le réseau perd</h3>
              <p>
                Taux de perte par case : coups qui font 3 et perdent la partie, divisés par les
                coups joués sur la case.
              </p>
            </div>
            <strong className="chart-current is-red">{percentOneText(cellRate)}</strong>
          </div>
          <CellHeatmap moves={metrics.cellMoves ?? []} losses={metrics.cellLosses ?? []} />
        </section>
      </div>

      <div className="chart-grid">
        <section className="chart-card chart-card--small" aria-labelledby="rate-title">
          <div className="chart-card-head">
            <div>
              <h3 id="rate-title">Victoires contre le bot fixe</h3>
              <p>
                Tests toutes les {TRAINING_CONFIG.evalEvery} parties. {SMOOTH_NOTE}
              </p>
            </div>
            <strong className="chart-current is-green">
              {percentText(smoothRate)}
            </strong>
          </div>

          <LiveChart
            series={[rateSeries]}
            xMin={0}
            xMax={maxGame}
            xMap={axis.map}
            xTicks={axis.ticks}
            yMin={0}
            yMax={1}
            yLabels={['100 %', '50 %', '0 %']}
            emptyText={
              metrics.games === 0
                ? `La première évaluation arrive après ${TRAINING_CONFIG.evalEvery} parties.`
                : `La prochaine évaluation arrive à la partie ${NUMBER.format(nextEvalGame)}.`
            }
            ariaLabel={`Courbe du score moyen contre le bot fixe par pas de ${METRIC_STEP} parties.`}
          />
        </section>

        <section className="chart-card chart-card--small" aria-labelledby="length-title">
          <div className="chart-card-head">
            <div>
              <h3 id="length-title">Durée des parties</h3>
              <p>{SMOOTH_NOTE}</p>
            </div>
            <strong className="chart-current">
              {smoothLength === null ? '—' : ONE_DECIMAL.format(smoothLength)}
            </strong>
          </div>

          <LiveChart
            series={[lengthSeries]}
            xMin={0}
            xMax={maxGame}
            xMap={axis.map}
            xTicks={axis.ticks}
            yMin={0}
            yMax={61}
            yLabels={['61', '30', '0']}
            emptyText="La courbe commence avec la première partie."
            ariaLabel={`Courbe de la durée moyenne par pas de ${METRIC_STEP} parties.`}
          />
        </section>

        <section
          className="chart-card chart-card--small chart-card--arena"
          aria-labelledby="arena-title"
        >
          <div className="chart-card-head">
            <div>
              <h3 id="arena-title">Force contre la version de référence</h3>
              <p>
                {metrics.referenceGame === null
                  ? `La version de référence sera enregistrée après ${TRAINING_CONFIG.arenaEvery} parties.`
                  : metrics.arenaGamesPlayed === 0
                    ? `Référence : version de la partie ${metrics.referenceGame}. Le premier match de ${TRAINING_CONFIG.arenaGames} parties arrive à la prochaine évaluation.`
                    : `Dernier match : ${metrics.arenaGamesPlayed} parties contre la version de la partie ${arenaReferenceGame}.${
                        arenaReferenceGame !== metrics.referenceGame
                          ? ` La référence actuelle est la partie ${metrics.referenceGame}.`
                          : ''
                      }`}{' '}
                50 % = même force. La référence est remplacée quand le score dépasse{' '}
                {Math.round(TRAINING_CONFIG.arenaPromotionScore * 100)} % sur{' '}
                {TRAINING_CONFIG.arenaGames} parties.{' '}
                {metrics.arenaElo !== null
                  ? `Elo estimé : ${metrics.arenaElo} (référence ${metrics.referenceElo}).`
                  : ''}
              </p>
            </div>
            <strong className={`chart-current${arenaTone}`}>
              {percentText(metrics.arenaScore)}
              {metrics.arenaElo !== null && (
                <span className="chart-elo"> · Elo {metrics.arenaElo}</span>
              )}
            </strong>
          </div>

          <LiveChart
            series={[arenaSeries]}
            xMin={0}
            xMax={maxGame}
            xMap={axis.map}
            xTicks={axis.ticks}
            yMin={0}
            yMax={1}
            yLabels={['100 %', '50 %', '0 %']}
            baseline={0.5}
            markers={arenaPromotions.map((game) => ({
              x: game,
              label: `Nouvelle version de référence : partie ${NUMBER.format(game)}`,
            }))}
            emptyText={arenaEmptyText}
            ariaLabel={`Dernier match de ${TRAINING_CONFIG.arenaGames} parties contre la version de référence, 50 % signifie une force égale.${
              arenaPromotions.length > 0
                ? ' Les traits verticaux marquent les changements de version de référence.'
                : ''
            }`}
          />

          {arenaPromotions.length > 0 && (
            <p className="chart-marker-note">
              <span className="chart-marker-key" aria-hidden="true" />
              Trait vertical : changement de version de référence. Le score repart autour de 50 %.
            </p>
          )}
        </section>
      </div>

      <section className="chart-card chart-card--elo" aria-labelledby="elo-title">
        <div className="chart-card-head">
          <div>
            <h3 id="elo-title">Elo par génération</h3>
            <p>
              Un match d’arène toutes les {TRAINING_CONFIG.arenaEvery} parties. La ligne
              pointillée est la référence actuelle ({NUMBER.format(metrics.referenceElo)}).
              Vert au-dessus, rouge en dessous.
            </p>
          </div>
          <strong className={`chart-current${eloTone}`}>
            {metrics.arenaElo === null ? '—' : NUMBER.format(metrics.arenaElo)}
          </strong>
        </div>
        <EloBars
          points={eloPoints}
          xMin={0}
          xMax={maxGame}
          xMap={axis.map}
          xTicks={axis.ticks}
          yMin={eloYMin}
          yMax={eloYMax}
          yLabels={eloYLabels}
          reference={metrics.referenceElo}
          emptyText={eloEmptyText}
          ariaLabel="Elo estimé après chaque match d’arène, en barres verticales. La ligne pointillée est la référence actuelle."
        />
      </section>

      <div className="chart-grid chart-grid--analysis">
        <section className="chart-card chart-card--small" aria-labelledby="entropy-title">
          <div className="chart-card-head">
            <div>
              <h3 id="entropy-title">Entropie de la politique</h3>
              <p>
                Incertitude des coups du réseau. {SMOOTH_NOTE} Bas = le réseau est sûr de son
                coup.
              </p>
            </div>
            <strong className="chart-current">
              {smoothEntropy === null ? '—' : `${DECIMAL.format(smoothEntropy)} nat`}
            </strong>
          </div>
          <LiveChart
            series={[entropySeries]}
            xMin={0}
            xMax={maxGame}
            xMap={axis.map}
            xTicks={axis.ticks}
            yMin={0}
            yMax={entropyMax}
            yLabels={[
              ONE_DECIMAL.format(entropyMax),
              ONE_DECIMAL.format(entropyMax / 2),
              '0',
            ]}
            emptyText="La courbe se remplit à partir des prochaines parties."
            ariaLabel={`Entropie moyenne de la politique par pas de ${METRIC_STEP} parties, en nats.`}
          />
        </section>

        <section
          className="chart-card chart-card--small chart-card--line3"
          aria-labelledby="line3-title"
        >
          <div className="chart-card-head">
            <div>
              <h3 id="line3-title">Pertes par coup de 3</h3>
              <p>
                Par pas de {METRIC_STEP} parties. Ligne pleine : toutes les pertes par 3.
                Pointillés : les volontaires seulement. {SMOOTH_NOTE}
              </p>
            </div>
            <strong className="chart-current is-red">{percentOneText(smoothLine3)}</strong>
          </div>

          <LiveChart
            series={[line3Series, line3VoluntarySeries]}
            xMin={0}
            xMax={maxGame}
            xMap={axis.map}
            xTicks={axis.ticks}
            yMin={0}
            yMax={1}
            yLabels={['100 %', '50 %', '0 %']}
            emptyText="La courbe se remplit à partir des prochaines parties ; les totaux restent dans le rapport."
            ariaLabel={`Courbe du taux de perte par coup de 3 par pas de ${METRIC_STEP} parties. La ligne pleine compte toutes les pertes, les pointillés les volontaires.`}
          />
          <p className="heatmap-note">
            Dernières 100 parties : {percentOneText(line3RecentRate)} de pertes par 3, dont{' '}
            {percentOneText(line3RecentVoluntaryRate)} volontaires.
          </p>
        </section>
      </div>

      <p className="train-footnote">
        Les pertes sont des moyennes par pas de {METRIC_STEP} parties. Les parts VND, l’avantage
        du 1er, les pertes par 3, le score contre le bot fixe, la durée et l’entropie suivent une
        moyenne glissante sur {SMOOTH_SHARE * 100} % du run, au moins {SMOOTH_MIN_STEPS} pas de{' '}
        {METRIC_STEP} parties. Le dernier pas peut être incomplet. Le score d’arène est le
        dernier match de {TRAINING_CONFIG.arenaGames} parties ; l’Elo est estimé contre la
        référence. Le bot fixe sert seulement de repère : le réseau apprend la politique et la
        valeur sans stratégie écrite à la main.
      </p>
    </div>
  );
}
