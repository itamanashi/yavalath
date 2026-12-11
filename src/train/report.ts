import { NETWORK_INFO } from '../game/nn';
import { SYMMETRY_COUNT } from '../game/symmetry';
import { SEARCH_CONFIG, SPEED_LABEL, TRAINING_CONFIG } from './config';
import { METRIC_STEP, buildMetricSteps, latestMetricStep } from './metricSteps';
import { buildCellStats, topLossCells } from './heatmap';
import { calibrationError, calibrationPoints, calibrationTotal } from './calibration';
import type {
  RecentResult,
  TrainerStatus,
  TrainMetrics,
  TrainingPoint,
  TrainSpeed,
} from './types';

const DATE = new Intl.DateTimeFormat('fr-FR', { dateStyle: 'short', timeStyle: 'medium' });

/** The raw log keeps one game out of 20, all event games and the last 100. */
const RAW_LOG_EVERY = 20;
const RAW_LOG_RECENT = 100;

const STATUS_LABEL: Record<TrainerStatus, string> = {
  idle: 'prêt',
  running: 'en cours',
  pausing: 'mise en pause',
  paused: 'en pause',
};

function num(value: number | null, digits = 4): string {
  if (value === null || !Number.isFinite(value)) return '—';
  return value.toFixed(digits);
}

function percent(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return '—';
  return `${(value * 100).toFixed(1)} %`;
}

/** Keeps the trend with every game, the events and the recent detail. */
function sampleHistory(points: TrainingPoint[]): TrainingPoint[] {
  if (points.length <= RAW_LOG_RECENT) return points;

  return points.filter((point, index) => {
    if (index === 0 || index === points.length - 1) return true;
    if (index >= points.length - RAW_LOG_RECENT) return true;
    if (point.game % RAW_LOG_EVERY === 0) return true;
    return point.evalWinRate !== null || point.arenaScore !== null;
  });
}

export interface TrainingReportInput {
  metrics: TrainMetrics;
  points: TrainingPoint[];
  recent: RecentResult[];
  speed: TrainSpeed;
  status: TrainerStatus;
  checkpoint: { game: number; savedAt: number } | null;
}

/**
 * Plain text report for an AI agent: a short summary first, the raw game
 * logs last. Nothing follows the logs.
 */
export function buildTrainingReport(input: TrainingReportInput): string {
  const { metrics, points, recent, speed, status, checkpoint } = input;
  const config = TRAINING_CONFIG;
  const simulations = config.simulations[speed];
  const steps = config.trainSteps[speed];
  const metricSteps = buildMetricSteps(points);
  const lastLoss = latestMetricStep(
    metricSteps,
    (step) => step.policyLoss !== null && step.valueLoss !== null,
  );
  const lastRate = latestMetricStep(metricSteps, (step) => step.evalWinRate !== null);
  const lastLength = latestMetricStep(metricSteps, (step) => step.avgLength !== null);
  const lastValidation = latestMetricStep(
    metricSteps,
    (step) =>
      step.valPolicyLoss !== null &&
      step.valValueLoss !== null &&
      step.validationGame === metrics.validationGame,
  );
  const line3Rate =
    metrics.line3Games > 0 ? metrics.line3Losses / metrics.line3Games : null;
  const line3VoluntaryRate =
    metrics.line3VoluntaryGames > 0
      ? metrics.line3VoluntaryLosses / metrics.line3VoluntaryGames
      : null;
  const line3ForcedLosses = metrics.line3VoluntaryGames - metrics.line3VoluntaryLosses;
  const line3RecentRate =
    metrics.line3RecentGames > 0
      ? metrics.line3RecentLosses / metrics.line3RecentGames
      : null;
  const line3VoluntaryRecentRate =
    metrics.line3RecentLosses > 0
      ? metrics.line3VoluntaryRecentLosses / metrics.line3RecentLosses
      : null;
  const line3RecentForced = metrics.line3RecentLosses - metrics.line3VoluntaryRecentLosses;
  const cellStats = buildCellStats(metrics.cellMoves ?? [], metrics.cellLosses ?? []);
  const cellMovesTotal = cellStats.reduce((sum, stat) => sum + stat.moves, 0);
  const cellLossesTotal = cellStats.reduce((sum, stat) => sum + stat.losses, 0);
  const worstCells = topLossCells(cellStats, 10, 200);
  const calibrationBins = metrics.valueBins ?? [];
  const calibrationPositions = calibrationTotal(calibrationBins);
  const calibrationGap = calibrationError(calibrationBins);
  const lastEntropy = latestMetricStep(metricSteps, (step) => step.policyEntropy !== null);
  const lines: string[] = [];

  lines.push('YAVALATH — RAPPORT D’ENTRAÎNEMENT');
  lines.push(`date: ${DATE.format(new Date())}`);
  lines.push(`état: ${STATUS_LABEL[status]}`);
  lines.push(
    `vitesse: ${SPEED_LABEL[speed]} · ${simulations} simulations par coup · ${steps} pas par partie`,
  );
  lines.push(
    checkpoint
      ? `sauvegarde: partie ${checkpoint.game} · ${DATE.format(new Date(checkpoint.savedAt))}`
      : 'sauvegarde: aucune',
  );
  lines.push(
    'lecture: tableaux CSV séparés par « ; » · décimales avec un point · champ vide = pas encore mesuré',
  );
  lines.push('');

  lines.push('MODÈLE');
  lines.push('méthode: AlphaZero (auto-jeu, MCTS PUCT, réseau politique-valeur)');
  lines.push(
    `réseau: 2 × ${NETWORK_INFO.hidden} · entrée ${NETWORK_INFO.inputSize} · politique ${NETWORK_INFO.policySize} · valeur ${NETWORK_INFO.valueHidden} → 1`,
  );
  lines.push(`paramètres: ${NETWORK_INFO.parameterCount} · Float32`);
  lines.push('départ: poids aléatoires · aucun exemple humain');
  lines.push('');

  lines.push('RÉGLAGES');
  lines.push(`recherche: ${simulations} simulations par coup`);
  lines.push(`apprentissage: ${steps} pas de ${config.batchSize} positions par partie`);
  lines.push(
    `taux: ${config.learningRate} / racine(1 + parties / ${config.learningRateHorizon})`,
  );
  lines.push(
    `mémoire: ${config.minBuffer} à ${config.maxBuffer} positions · tirage uniforme · ${SYMMETRY_COUNT} symétries (6 rotations, 6 réflexions)`,
  );
  lines.push(
    `exploration: Dirichlet α ${SEARCH_CONFIG.dirichletAlpha} · poids ${SEARCH_CONFIG.dirichletWeight} · température 1 sur ${SEARCH_CONFIG.temperaturePlies} coups`,
  );
  lines.push('ouverture: premier joueur alterné · aléatoire 1 partie sur 5');
  lines.push(
    `évaluation: ${config.evalGames} parties contre un bot fixe toutes les ${config.evalEvery} · ${config.evalSimulations} simulations · un changement d’adversaire remet la courbe à zéro`,
  );
  lines.push(
    `validation: ${config.validationSize} positions de parties séparées, figées à la partie ${
      metrics.validationGame ?? config.validationStartGame
    }, renouvelées tous les ${config.validationRefreshEvery} · mesurées toutes les ${config.validationEvery} parties · jamais utilisées pour l’apprentissage`,
  );
  lines.push(
    `arène: ${config.arenaGames} parties toutes les ${config.arenaEvery} contre la référence · ${config.arenaSimulations} simulations · dernier match, sans cumul · promotion à ${Math.round(
      config.arenaPromotionScore * 100,
    )} % · 50 % = même force`,
  );
  lines.push(
    `moyennes: pas de ${METRIC_STEP} parties · le dernier pas peut être incomplet`,
  );
  lines.push(
    `sauvegarde auto: toutes les ${config.checkpointEvery} parties · en pause et à la fermeture · au plus une toutes les ${
      config.checkpointMinIntervalMs / 1000
    } s · buffer récent de ${config.checkpointBufferSize} positions`,
  );
  lines.push('');

  lines.push('RÉSULTATS');
  lines.push('note: pertes, score et durée = moyenne du dernier pas de 100 parties');
  if (metrics.resumeWarning) lines.push(`reprise: ${metrics.resumeWarning}`);
  lines.push(`parties: ${metrics.games}`);
  lines.push(`pas d’optimisation: ${metrics.steps}`);
  lines.push(`positions: ${metrics.positions}`);
  lines.push(`noirs / bleus / nuls: ${metrics.blackWins} / ${metrics.blueWins} / ${metrics.draws}`);
  lines.push(
    `premier joueur: ${
      metrics.firstPlayerGames > 0
        ? `${metrics.firstPlayerWins} victoires sur ${metrics.firstPlayerGames} parties`
        : '— (mesure à partir de la reprise)'
    }`,
  );
  lines.push(
    `pertes par coup de 3: ${metrics.line3Losses} sur ${metrics.line3Games} mesurées (${percent(line3Rate)}) · ${metrics.line3RecentLosses} sur ${metrics.line3RecentGames} dernières (${percent(line3RecentRate)})`,
  );
  lines.push(
    `répartition (règle actuelle): ${metrics.line3VoluntaryLosses} volontaires sur ${metrics.line3VoluntaryGames} pertes par 3 mesurées (${percent(line3VoluntaryRate)}) · ${line3ForcedLosses} forcées · ${metrics.line3VoluntaryRecentLosses} sur ${metrics.line3RecentLosses} dernières (${percent(line3VoluntaryRecentRate)}) · ${line3RecentForced} forcées`,
  );
  lines.push(
    'note line3: le total et le récent couvrent toutes les parties ; la répartition volontaire/forcée ne couvre que les parties mesurées avec la règle actuelle. Un blocage qui fait 3 est forcé s’il empêche un 4 immédiat.',
  );
  lines.push(`perte politique: ${num(lastLoss?.policyLoss ?? null)}`);
  lines.push(`perte valeur: ${num(lastLoss?.valueLoss ?? null)}`);
  lines.push(`perte totale: ${num(lastLoss?.totalLoss ?? null)}`);
  lines.push(`validation politique: ${num(lastValidation?.valPolicyLoss ?? null)}`);
  lines.push(`validation valeur: ${num(lastValidation?.valValueLoss ?? null)}`);
  lines.push(`validation totale: ${num(lastValidation?.valTotalLoss ?? null)}`);
  lines.push(`score contre le bot fixe: ${num(lastRate?.evalWinRate ?? null, 3)} (repère, peut saturer)`);
  lines.push(
    `référence: ${metrics.referenceGame === null ? '—' : `partie ${metrics.referenceGame}`}`,
  );
  const arenaReferenceGame = metrics.arenaScoreReferenceGame ?? metrics.referenceGame;
  lines.push(
    `score contre la référence: ${num(metrics.arenaScore, 3)}${
      metrics.arenaGamesPlayed > 0
        ? ` sur ${metrics.arenaGamesPlayed} parties (dernier match${
            arenaReferenceGame === null ? '' : `, version de la partie ${arenaReferenceGame}`
          })`
        : ''
    }`,
  );
  if (
    arenaReferenceGame !== null &&
    metrics.referenceGame !== null &&
    arenaReferenceGame !== metrics.referenceGame
  ) {
    lines.push(`référence actuelle: partie ${metrics.referenceGame} · le dernier match est antérieur`);
  }
  lines.push(
    `niveau estimé (Elo): ${metrics.arenaElo ?? '—'} · référence ${metrics.referenceElo}`,
  );
  lines.push(`durée moyenne: ${num(lastLength?.avgLength ?? null, 2)}`);
  lines.push(`dernière partie: ${metrics.lastResult ?? '—'}`);
  lines.push(`entropie politique: ${num(lastEntropy?.policyEntropy ?? null)} (nats, dernier pas)`);
  lines.push(
    `calibration valeur: ${
      calibrationGap === null
        ? '—'
        : `${(calibrationGap * 100).toFixed(1)} pts d’écart moyen`
    } sur ${calibrationPositions} positions`,
  );
  lines.push('');

  if (cellMovesTotal > 0) {
    lines.push('CASES — TAUX DE PERTE PAR COUP DE 3');
    lines.push(
      `note: coups joués sur chaque case et coups qui ont fait 3 et perdu la partie · taux global ${percent(
        cellLossesTotal / cellMovesTotal,
      )} · les 10 pires cases avec au moins 200 coups`,
    );
    lines.push('case;coups;pertes;taux');
    for (const stat of worstCells) {
      lines.push(
        [
          stat.cell + 1,
          stat.moves,
          stat.losses,
          stat.rate === null ? '' : stat.rate.toFixed(4),
        ].join(';'),
      );
    }
    lines.push('');
  }

  if (calibrationPositions > 0) {
    lines.push('CALIBRATION DE LA VALEUR');
    lines.push(
      'note: valeur prédite contre résultat réel (+1 victoire, -1 défaite, 0 nul), par tranche de valeur prédite',
    );
    lines.push('tranche;positions;valeur_predite;resultat_reel');
    for (const point of calibrationPoints(calibrationBins)) {
      lines.push(
        [point.label, point.count, point.predicted.toFixed(3), point.actual.toFixed(3)].join(';'),
      );
    }
    lines.push('');
  }

  if (metricSteps.length > 0) {
    lines.push(`MOYENNES PAR PAS DE ${METRIC_STEP} PARTIES`);
    lines.push(
      'fin_pas;parties;perte_politique;perte_valeur;perte_totale;perte_politique_validation;perte_valeur_validation;perte_totale_validation;jeu_validation;score_evaluation;duree_moyenne;score_reference;parties_arene;taux_line3;taux_line3_volontaire;taux_noir;taux_bleu;taux_nuls;taux_premier;taux_second;entropie',
    );
    for (const step of metricSteps) {
      lines.push(
        [
          step.game,
          step.games,
          step.policyLoss === null ? '' : step.policyLoss.toFixed(4),
          step.valueLoss === null ? '' : step.valueLoss.toFixed(4),
          step.totalLoss === null ? '' : step.totalLoss.toFixed(4),
          step.valPolicyLoss === null ? '' : step.valPolicyLoss.toFixed(4),
          step.valValueLoss === null ? '' : step.valValueLoss.toFixed(4),
          step.valTotalLoss === null ? '' : step.valTotalLoss.toFixed(4),
          step.validationGame === null ? '' : String(step.validationGame),
          step.evalWinRate === null ? '' : step.evalWinRate.toFixed(3),
          step.avgLength === null ? '' : step.avgLength.toFixed(2),
          step.arenaScore === null ? '' : step.arenaScore.toFixed(3),
          step.arenaGamesPlayed === null ? '' : String(step.arenaGamesPlayed),
          step.line3Rate === null ? '' : step.line3Rate.toFixed(4),
          step.line3VoluntaryRate === null ? '' : step.line3VoluntaryRate.toFixed(4),
          step.blackRate === null ? '' : step.blackRate.toFixed(3),
          step.blueRate === null ? '' : step.blueRate.toFixed(3),
          step.vndDrawRate === null ? '' : step.vndDrawRate.toFixed(3),
          step.firstRate === null ? '' : step.firstRate.toFixed(3),
          step.secondRate === null ? '' : step.secondRate.toFixed(3),
          step.policyEntropy === null ? '' : step.policyEntropy.toFixed(3),
        ].join(';'),
      );
    }
    lines.push('');
  }

  if (recent.length > 0) {
    lines.push('LOGS — DERNIÈRES PARTIES');
    lines.push('partie;résultat');
    for (const entry of recent) {
      lines.push(`${entry.game};${entry.text}`);
    }
    lines.push('');
  }

  lines.push('LOGS — HISTORIQUE PAR PARTIE (ÉCHANTILLON)');
  lines.push(
    `échantillon: 1 partie sur ${RAW_LOG_EVERY}, toutes les évaluations d’arène et les ${RAW_LOG_RECENT} dernières · les moyennes par pas de ${METRIC_STEP} restent complètes`,
  );
  lines.push(
    'partie;perte_politique;perte_valeur;longueur_moyenne;score_evaluation;score_reference;parties_arene',
  );
  for (const point of sampleHistory(points)) {
    lines.push(
      [
        point.game,
        point.policyLoss === null ? '' : point.policyLoss.toFixed(4),
        point.valueLoss === null ? '' : point.valueLoss.toFixed(4),
        point.avgLength === null ? '' : point.avgLength.toFixed(2),
        point.evalWinRate === null ? '' : point.evalWinRate.toFixed(3),
        point.arenaScore == null ? '' : point.arenaScore.toFixed(3),
        point.arenaGamesPlayed == null ? '' : String(point.arenaGamesPlayed),
      ].join(';'),
    );
  }

  return lines.join('\n');
}

/** Clipboard write with a fallback for browsers that block the async API. */
export async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fall back to the old selection method below.
  }

  const area = document.createElement('textarea');
  try {
    area.value = text;
    area.setAttribute('readonly', '');
    area.style.position = 'fixed';
    area.style.top = '0';
    area.style.left = '0';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    return document.execCommand('copy');
  } catch {
    return false;
  } finally {
    area.remove();
  }
}
