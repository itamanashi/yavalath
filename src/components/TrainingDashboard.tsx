import { useEffect, useState } from 'react';
import type { TrainerController } from '../train/useTrainer';
import type { TrainerStatus } from '../train/types';
import { TIME_BAND_WIDTHS, buildTimeAxis } from '../train/timeAxis';
import { buildTrainingReport, copyText } from '../train/report';
import { TRAINING_CONFIG } from '../train/config';
import { METRIC_STEP, buildMetricSteps, latestMetricStep } from '../train/metricSteps';
import LiveChart, { type ChartSeries } from './LiveChart';

const NUMBER = new Intl.NumberFormat('fr-FR');
const DECIMAL = new Intl.NumberFormat('fr-FR', {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});
const ONE_DECIMAL = new Intl.NumberFormat('fr-FR', { maximumFractionDigits: 1 });
const PERCENT = new Intl.NumberFormat('fr-FR', { style: 'percent', maximumFractionDigits: 0 });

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

/**
 * The first 100-game average covers games 1–100, but its point sits at game
 * 100. Extend it back to the left edge so the chart does not start with a
 * blank band, mostly visible on short runs.
 */
function withStart(points: Array<{ x: number; y: number }>): Array<{ x: number; y: number }> {
  if (points.length === 0 || points[0].x <= 0) return points;
  return [{ x: 0, y: points[0].y }, ...points];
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
  const lastRate = latestMetricStep(metricSteps, (step) => step.evalWinRate !== null);
  const lastLength = latestMetricStep(metricSteps, (step) => step.avgLength !== null);
  const policyLoss = lastLoss?.policyLoss ?? null;
  const valueLoss = lastLoss?.valueLoss ?? null;
  const totalLoss = lastLoss?.totalLoss ?? null;
  const evalWinRate = lastRate?.evalWinRate ?? null;
  const avgLength = lastLength?.avgLength ?? null;
  const lastValidation = latestMetricStep(
    metricSteps,
    (step) => step.valPolicyLoss !== null && step.valValueLoss !== null,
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
      .filter((step) => step.valPolicyLoss !== null)
      .map((step) => ({ x: step.game, y: step.valPolicyLoss as number })),
  };
  const valValueSeries: ChartSeries = {
    id: 'val-value',
    color: '#8e8e93',
    dash: true,
    points: lossSteps
      .filter((step) => step.valValueLoss !== null)
      .map((step) => ({ x: step.game, y: step.valValueLoss as number })),
  };

  const ratePoints = metricSteps
    .filter((step) => step.evalWinRate !== null)
    .map((step) => ({ x: step.game, y: step.evalWinRate as number }));
  const rateSeries: ChartSeries = {
    id: 'rate',
    color: '#15803d',
    fill: true,
    points: ratePoints,
  };

  const lengthPoints = metricSteps
    .filter((step) => step.avgLength !== null)
    .map((step) => ({ x: step.game, y: step.avgLength as number }));
  const lengthSeries: ChartSeries = {
    id: 'length',
    color: '#0f7c90',
    fill: true,
    points: withStart(lengthPoints),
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
  const arenaTone =
    metrics.arenaScore === null || metrics.arenaScore === 0.5
      ? ''
      : metrics.arenaScore > 0.5
        ? ' is-green'
        : ' is-red';
  const arenaEmptyText =
    metrics.referenceGame === null
      ? `La version de référence sera choisie après ${TRAINING_CONFIG.arenaEvery} parties.`
      : 'Le premier score arrive à la prochaine évaluation.';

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
            Noir {metrics.blackWins} · Bleu {metrics.blueWins} · Nuls {metrics.draws}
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
          <span className="train-stat-label">Victoires</span>
          <strong className="is-accent">{percentText(evalWinRate)}</strong>
          <span className="train-stat-sub">
            contre un bot fixe · pas de {METRIC_STEP}
          </span>
        </div>
      </div>

      <section className="chart-card chart-card--loss" aria-labelledby="loss-title">
        <div className="chart-card-head">
          <div>
            <h3 id="loss-title">Perte du modèle</h3>
            <p>
              Moyenne par pas de {METRIC_STEP} parties, depuis la partie 0. Le tiers récent prend{' '}
              {TIME_BAND_WIDTHS[2]} % de la largeur. Les lignes grises pointillées sont la
              validation, sur des positions figées.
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
          emptyText="La perte apparaît après les premières parties d’entraînement."
          ariaLabel={`Courbe des pertes moyennes par pas de ${METRIC_STEP} parties, depuis la partie zéro. Les lignes pointillées grises sont la validation sur des positions figées.`}
        />
      </section>

      <div className="chart-grid">
        <section className="chart-card chart-card--small" aria-labelledby="rate-title">
          <div className="chart-card-head">
            <div>
              <h3 id="rate-title">Victoires contre le bot fixe</h3>
              <p>
                Moyenne par pas de {METRIC_STEP} des tests, toutes les{' '}
                {TRAINING_CONFIG.evalEvery} parties.
              </p>
            </div>
            <strong className="chart-current is-green">
              {percentText(evalWinRate)}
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
              <p>Moyenne par pas de {METRIC_STEP} parties.</p>
            </div>
            <strong className="chart-current">
              {avgLength === null ? '—' : ONE_DECIMAL.format(avgLength)}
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
                  ? 'Score cumulé. La référence sera enregistrée à la prochaine évaluation.'
                  : metrics.arenaGamesPlayed === 0
                    ? `Référence : version de la partie ${metrics.referenceGame}. Le premier score arrive à la prochaine évaluation.`
                    : `Score cumulé sur ${metrics.arenaGamesPlayed} parties d’arène contre la version de la partie ${metrics.referenceGame}.`}{' '}
                50 % = même force. La référence est remplacée quand le score dépasse{' '}
                {Math.round(TRAINING_CONFIG.arenaPromotionScore * 100)} % sur{' '}
                {TRAINING_CONFIG.arenaWindowGames} parties.
              </p>
            </div>
            <strong className={`chart-current${arenaTone}`}>
              {percentText(metrics.arenaScore)}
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
            ariaLabel={`Score cumulé contre la version de référence, 50 % signifie une force égale.${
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

      <p className="train-footnote">
        Les pertes, le score contre le bot fixe et la durée sont des moyennes par pas de{' '}
        {METRIC_STEP} parties. Le dernier pas peut être incomplet. Axe du temps compressé :
        ancien {TIME_BAND_WIDTHS[0]} %, milieu {TIME_BAND_WIDTHS[1]} %, récent{' '}
        {TIME_BAND_WIDTHS[2]} %. Le bot fixe sert seulement de test : le réseau apprend la
        politique et la valeur sans stratégie écrite à la main.
      </p>
    </div>
  );
}
