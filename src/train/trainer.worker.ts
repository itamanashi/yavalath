import { BOARD_SIZE, createBoard } from '../game/yavalath';
import { NETWORK_INFO, PolicyValueNet, type NetSample } from '../game/nn';
import {
  INPUT_SIZE,
  LEGACY_INPUT_SIZE,
  migrateLegacyInput,
} from '../game/encoding';
import {
  isVoluntaryLine3Loss,
  playArenaMatch,
  playEvaluationGame,
  playSelfPlayGame,
  type TrainingExample,
} from '../game/selfplay';
import { eloFromScore } from './elo';
import { emptyCalibration, type CalibrationBin } from './calibration';
import { SYMMETRY_COUNT, symmetrySample } from '../game/symmetry';
import { TRAINING_CONFIG } from './config';
import {
  clearCheckpoint,
  clearPlayModel,
  listCheckpointCopies,
  loadCheckpoint,
  loadCheckpointCopy,
  saveCheckpoint,
  saveCheckpointCopy,
  savePlayModel,
  type CheckpointSnapshot,
} from './checkpoint';
import {
  EMPTY_METRICS,
  type LiveGame,
  type RecentResult,
  type TrainCommand,
  type TrainerEvent,
  type TrainerStatus,
  type TrainMetrics,
  type TrainingPoint,
  type TrainSpeed,
} from './types';

const CONFIG = TRAINING_CONFIG;

let net = new PolicyValueNet();
let buffer: TrainingExample[] = [];
let games = 0;
let steps = 0;
let blackWins = 0;
let blueWins = 0;
let draws = 0;
let firstPlayerGames = 0;
let firstPlayerWins = 0;
let line3Losses = 0;
let line3VoluntaryLosses = 0;
let line3VoluntaryGames = 0;
let line3Games = 0;
let line3Recent: number[] = [];
let line3VoluntaryRecent: number[] = [];
let cellMoves: number[] = new Array(BOARD_SIZE).fill(0);
let cellLosses: number[] = new Array(BOARD_SIZE).fill(0);
let valueBins: CalibrationBin[] = emptyCalibration();
let lengths: number[] = [];
let lastLosses: { policy: number; value: number } | null = null;
let validationSet: NetSample[] = [];
let validationLosses: { policy: number; value: number } | null = null;
let validationGame: number | null = null;
let evalWinRate: number | null = null;
let arenaScore: number | null = null;
let arenaGamesPlayed = 0;
let arenaScoreReferenceGame: number | null = null;
let arenaElo: number | null = null;
let referenceNet: PolicyValueNet | null = null;
let referenceGame = 0;
let referenceElo: number = TRAINING_CONFIG.arenaInitialElo;
let arenaPromotions: number[] = [];
let lastResult: string | null = null;
let lastResultWinner: 1 | 2 | null = null;
let points: TrainingPoint[] = [];
let recent: RecentResult[] = [];
let speed: TrainSpeed = 'normal';
let running = false;
let session = 0;
let saving: Promise<void> = Promise.resolve();
let storageGeneration = 0;
let queue: Promise<void> = Promise.resolve();
let lastSavedAt = 0;
let resumeWarning: string | null = null;

function post(event: TrainerEvent): void {
  (self.postMessage as (message: TrainerEvent) => void)(event);
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// A message task is not throttled in a background tab like setTimeout is.
const yieldChannel = new MessageChannel();
const yieldResolvers: Array<() => void> = [];
yieldChannel.port1.onmessage = () => {
  yieldResolvers.shift()?.();
};
// Explicit start: harmless in browsers, required on some MessagePort hosts.
yieldChannel.port1.start();

function yieldToLoop(): Promise<void> {
  return new Promise((resolve) => {
    yieldResolvers.push(resolve);
    yieldChannel.port2.postMessage(null);
  });
}

function averageLength(): number | null {
  if (lengths.length === 0) return null;
  return lengths.reduce((sum, value) => sum + value, 0) / lengths.length;
}

function shuffle<T>(items: T[]): T[] {
  for (let i = items.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [items[i], items[j]] = [items[j], items[i]];
  }
  return items;
}

function restoreTrainingExample(sample: TrainingExample): TrainingExample | null {
  if (!sample || !sample.x || !sample.policy) return null;
  if (sample.policy.length !== BOARD_SIZE || !Number.isFinite(sample.value)) return null;
  if (sample.player !== 1 && sample.player !== 2) return null;

  let x = sample.x;
  if (x.length === LEGACY_INPUT_SIZE) {
    const migrated = migrateLegacyInput(x);
    if (!migrated) return null;
    x = migrated;
  }
  if (x.length !== INPUT_SIZE) return null;

  return {
    x,
    policy: sample.policy,
    value: sample.value,
    player: sample.player,
    game: Number.isInteger(sample.game) ? sample.game : 0,
  };
}

function restoreValidationSample(sample: NetSample): NetSample | null {
  if (!sample || !sample.x || !sample.policy) return null;
  if (sample.policy.length !== BOARD_SIZE || !Number.isFinite(sample.value)) return null;

  let x = sample.x;
  if (x.length === LEGACY_INPUT_SIZE) {
    const migrated = migrateLegacyInput(x);
    if (!migrated) return null;
    x = migrated;
  }
  if (x.length !== INPUT_SIZE) return null;

  return { x, policy: sample.policy, value: sample.value };
}

function restoreCalibration(values: CalibrationBin[] | undefined): CalibrationBin[] {
  const bins = emptyCalibration();
  if (!Array.isArray(values)) return bins;
  for (let index = 0; index < bins.length; index += 1) {
    const value = values[index];
    if (!value || !Number.isFinite(value.count) || value.count <= 0) continue;
    bins[index] = {
      count: Math.floor(value.count),
      predictedSum: Number.isFinite(value.predictedSum) ? value.predictedSum : 0,
      outcomeSum: Number.isFinite(value.outcomeSum) ? value.outcomeSum : 0,
    };
  }
  return bins;
}

/** One counter per cell; a damaged or missing array starts at zero. */
function restoreCellCounters(values: number[] | undefined): number[] {
  const counters = new Array(BOARD_SIZE).fill(0);
  if (!Array.isArray(values)) return counters;
  for (let cell = 0; cell < BOARD_SIZE; cell += 1) {
    const value = values[cell];
    if (typeof value === 'number' && Number.isFinite(value) && value > 0) {
      counters[cell] = Math.floor(value);
    }
  }
  return counters;
}

function currentMetrics(): TrainMetrics {
  const average = averageLength();
  return {
    games,
    positions: buffer.length,
    steps,
    policyLoss: lastLosses?.policy ?? null,
    valueLoss: lastLosses?.value ?? null,
    totalLoss: lastLosses ? lastLosses.policy + lastLosses.value : null,
    evalWinRate,
    arenaScore,
    arenaGamesPlayed,
    arenaScoreReferenceGame,
    referenceGame: referenceNet ? referenceGame : null,
    arenaPromotions: arenaPromotions.slice(),
    avgLength: average,
    blackWins,
    blueWins,
    draws,
    firstPlayerGames,
    firstPlayerWins,
    validationGame,
    arenaElo,
    referenceElo,
    line3Losses,
    line3VoluntaryLosses,
    line3VoluntaryGames,
    line3Games,
    line3RecentLosses: line3Recent.reduce((sum, value) => sum + value, 0),
    line3VoluntaryRecentLosses: line3VoluntaryRecent.reduce((sum, value) => sum + value, 0),
    line3RecentGames: line3Recent.length,
    cellMoves: cellMoves.slice(),
    cellLosses: cellLosses.slice(),
    valueBins: valueBins.map((bin) => ({ ...bin })),
    resumeWarning,
    lastResult,
    lastResultWinner,
  };
}

function currentPoint(
  trainedThisGame: boolean,
  validationEvaluatedThisGame: boolean,
  evaluatedThisGame: boolean,
  arenaEvaluatedThisGame: boolean,
  facts: {
    winner: 1 | 2 | null;
    startingPlayer: 1 | 2;
    line3Loss: boolean;
    line3Voluntary: boolean;
    policyEntropy: number;
  },
): TrainingPoint {
  const average = averageLength();
  return {
    game: games,
    policyLoss: trainedThisGame && lastLosses ? lastLosses.policy : null,
    valueLoss: trainedThisGame && lastLosses ? lastLosses.value : null,
    valPolicyLoss:
      validationEvaluatedThisGame && validationLosses ? validationLosses.policy : null,
    valValueLoss:
      validationEvaluatedThisGame && validationLosses ? validationLosses.value : null,
    validationGame: validationEvaluatedThisGame ? validationGame : null,
    avgLength: average,
    evalWinRate: evaluatedThisGame ? evalWinRate : null,
    arenaScore: arenaEvaluatedThisGame ? arenaScore : null,
    arenaGamesPlayed: arenaEvaluatedThisGame ? arenaGamesPlayed : null,
    arenaElo: arenaEvaluatedThisGame ? arenaElo : null,
    referenceElo: arenaEvaluatedThisGame ? referenceElo : null,
    line3Loss: facts.line3Loss ? 1 : 0,
    line3Voluntary: facts.line3Voluntary ? 1 : 0,
    result: facts.winner === null ? 0 : facts.winner,
    firstPlayerResult:
      facts.winner === null ? 0 : facts.winner === facts.startingPlayer ? 1 : -1,
    policyEntropy: facts.policyEntropy,
  };
}

function resultText(winner: 1 | 2 | null, plies: number): string {
  if (winner === null) return `Match nul en ${plies} coups.`;
  return `${winner === 1 ? 'Noir gagne' : 'Bleu gagne'} en ${plies} coups.`;
}

/** Keeps one game number per reference change, for the arena chart. */
function recordPromotion(game: number): void {
  if (arenaPromotions[arenaPromotions.length - 1] !== game) {
    arenaPromotions.push(game);
  }
}

function resetAll(): void {
  net = new PolicyValueNet();
  buffer = [];
  games = 0;
  steps = 0;
  blackWins = 0;
  blueWins = 0;
  draws = 0;
  firstPlayerGames = 0;
  firstPlayerWins = 0;
  line3Losses = 0;
  line3VoluntaryLosses = 0;
  line3VoluntaryGames = 0;
  line3Games = 0;
  line3Recent = [];
  line3VoluntaryRecent = [];
  cellMoves = new Array(BOARD_SIZE).fill(0);
  cellLosses = new Array(BOARD_SIZE).fill(0);
  valueBins = emptyCalibration();
  lengths = [];
  lastLosses = null;
  validationSet = [];
  validationLosses = null;
  validationGame = null;
  evalWinRate = null;
  arenaScore = null;
  arenaGamesPlayed = 0;
  arenaScoreReferenceGame = null;
  arenaElo = null;
  resumeWarning = null;
  referenceNet = null;
  referenceGame = 0;
  referenceElo = TRAINING_CONFIG.arenaInitialElo;
  arenaPromotions = [];
  lastResult = null;
  lastResultWinner = null;
  points = [];
  recent = [];
}

function sendLive(
  board: ArrayLike<number>,
  number: number,
  turn: 1 | 2,
  moveNumber: number,
  lastMove: number | null,
  finished = false,
  winner: 1 | 2 | null = null,
): void {
  const live: LiveGame = {
    number,
    board: Array.from(board),
    turn,
    moveNumber,
    lastMove,
    finished,
    winner,
  };
  post({ type: 'live', live });
}

function drawBatch(): TrainingExample[] {
  const batch: TrainingExample[] = [];
  for (let i = 0; i < CONFIG.batchSize; i += 1) {
    const sample = buffer[Math.floor(Math.random() * buffer.length)];
    batch.push(symmetrySample(sample, Math.floor(Math.random() * SYMMETRY_COUNT)));
  }
  return batch;
}

/**
 * Freezes whole games, not random positions, so validation positions never
 * leak into training. The set is renewed after `validationRefreshEvery`
 * games; the new validation games are removed from the buffer too.
 */
function captureValidationSet(): void {
  if (games < CONFIG.validationStartGame || buffer.length < CONFIG.validationMinBuffer) return;
  if (
    validationSet.length > 0 &&
    validationGame !== null &&
    games - validationGame < CONFIG.validationRefreshEvery
  ) {
    return;
  }

  const groups = new Map<number, number[]>();
  buffer.forEach((sample, index) => {
    if (!Number.isInteger(sample.game) || sample.game <= 0) return;
    const group = groups.get(sample.game);
    if (group) group.push(index);
    else groups.set(sample.game, [index]);
  });

  const gameIds = shuffle([...groups.keys()]);
  const pickedIndices: number[] = [];
  for (const game of gameIds) {
    if (pickedIndices.length >= CONFIG.validationSize) break;
    pickedIndices.push(...(groups.get(game) ?? []));
  }
  if (pickedIndices.length === 0) return;

  const picked = new Set(pickedIndices);
  const samples = pickedIndices
    .map((index) => buffer[index])
    .filter((sample) => sample.x.length === INPUT_SIZE)
    .slice(0, CONFIG.validationSize)
    .map((sample) => ({ x: sample.x, policy: sample.policy, value: sample.value }));

  if (samples.length === 0) return;

  validationSet = samples;
  buffer = buffer.filter((_, index) => !picked.has(index));
  validationGame = games;
  validationLosses = null;
  post({
    type: 'activity',
    text: `Jeu de validation renouvelé · partie ${games} · ${samples.length} positions de parties séparées.`,
  });
}

function snapshot(): CheckpointSnapshot {
  return {
    savedAt: Date.now(),
    games,
    steps,
    blackWins,
    blueWins,
    draws,
    firstPlayerGames,
    firstPlayerWins,
    line3Losses,
    line3VoluntaryLosses,
    line3VoluntaryGames,
    line3Games,
    line3Recent: line3Recent.slice(),
    line3VoluntaryRecent: line3VoluntaryRecent.slice(),
    cellMoves: cellMoves.slice(),
    cellLosses: cellLosses.slice(),
    valueBins: valueBins.map((bin) => ({ ...bin })),
    lengths: lengths.slice(),
    evalWinRate,
    arenaScore,
    arenaGamesPlayed,
    arenaScoreReferenceGame,
    arenaElo,
    referenceElo,
    arenaFormat: 'match200',
    policyLoss: lastLosses?.policy ?? null,
    valueLoss: lastLosses?.value ?? null,
    lastResult,
    lastResultWinner,
    referenceGame,
    arenaPromotions: arenaPromotions.slice(),
    points: points.slice(),
    recent: recent.slice(),
    weights: net.exportWeights(),
    referenceWeights: referenceNet ? referenceNet.exportWeights() : null,
    validation: validationSet,
    validationPolicyLoss: validationLosses?.policy ?? null,
    validationValueLoss: validationLosses?.value ?? null,
    validationGame,
    evalOpponent: 'bot',
    inputSize: INPUT_SIZE,
    buffer: buffer.slice(-CONFIG.checkpointBufferSize),
    optimizer: net.exportOptimizer(),
  };
}

/** Writes are serialised so two saves never interleave. */
function persistCheckpoint(): Promise<void> {
  if (games === 0) return Promise.resolve();

  const data = snapshot();
  const savedGame = games;
  const savedAt = data.savedAt;
  const generation = storageGeneration;

  saving = saving.then(async () => {
    if (generation !== storageGeneration) return;

    let checkpointSaved = false;
    try {
      await saveCheckpoint(data);
      checkpointSaved = true;
    } catch {
      // Private mode or a full disk: keep training, just skip this save.
    }

    try {
      await savePlayModel({
        savedAt,
        games: savedGame,
        inputSize: INPUT_SIZE,
        weights: data.weights,
      });
    } catch {
      // The game can keep using the previous play model.
    }

    if (generation !== storageGeneration) {
      // A reset happened while this save was in flight: delete its snapshots.
      await clearCheckpoint().catch(() => {});
      await clearPlayModel().catch(() => {});
      return;
    }

    if (checkpointSaved) {
      lastSavedAt = Date.now();
      post({ type: 'checkpoint', game: savedGame, savedAt });
    }
  });

  return saving;
}

async function restoreCheckpoint(): Promise<void> {
  try {
    const saved = await loadCheckpoint();
    if (!saved) return;

    const legacyInput =
      saved.weights[0]?.length === NETWORK_INFO.hidden * LEGACY_INPUT_SIZE;
    if (!net.importWeights(saved.weights)) {
      post({
        type: 'activity',
        text: 'Sauvegarde incompatible avec ce réseau. Un nouveau modèle va démarrer.',
      });
      return;
    }

    let migrated = net.migratedFromLegacy;
    const optimizerRestored = saved.optimizer ? net.importOptimizer(saved.optimizer) : false;
    // Old checkpoints were evaluated against random play. The curves are not
    // comparable, so the evaluation history starts again with the fixed bot.
    const evalChanged = saved.evalOpponent !== 'bot';
    // Version 1 used 20-game cumulative arena matches; those points are not
    // comparable with the new 200-game last-match score.
    const legacyArena = saved.version === 1 || saved.arenaFormat !== 'match200';

    games = saved.games;
    steps = saved.steps;
    blackWins = saved.blackWins;
    blueWins = saved.blueWins;
    draws = saved.draws;
    firstPlayerGames =
      typeof saved.firstPlayerGames === 'number' && Number.isFinite(saved.firstPlayerGames)
        ? Math.max(0, Math.floor(saved.firstPlayerGames))
        : 0;
    firstPlayerWins =
      typeof saved.firstPlayerWins === 'number' && Number.isFinite(saved.firstPlayerWins)
        ? Math.max(0, Math.floor(saved.firstPlayerWins))
        : 0;
    firstPlayerWins = Math.min(firstPlayerWins, firstPlayerGames);
    // Version 3 counts a forced block that makes three as forced. Older
    // counters used a wider rule, so only the voluntary split is reset.
    const voluntaryKnown =
      typeof saved.line3VoluntaryLosses === 'number' && (saved.version ?? 0) >= 3;
    const line3Reset = !voluntaryKnown && (saved.line3Games ?? 0) > 0;
    line3Losses =
      typeof saved.line3Losses === 'number' && Number.isFinite(saved.line3Losses)
        ? Math.max(0, Math.floor(saved.line3Losses))
        : 0;
    line3Games =
      typeof saved.line3Games === 'number' && Number.isFinite(saved.line3Games)
        ? Math.max(0, Math.floor(saved.line3Games))
        : 0;
    line3Losses = Math.min(line3Losses, line3Games);
    line3Recent =
      line3Games > 0 && Array.isArray(saved.line3Recent)
        ? saved.line3Recent.filter((value) => value === 0 || value === 1).slice(-100)
        : [];
    if (voluntaryKnown) {
      line3VoluntaryGames =
        typeof saved.line3VoluntaryGames === 'number' &&
        Number.isFinite(saved.line3VoluntaryGames)
          ? Math.max(0, Math.floor(saved.line3VoluntaryGames))
          : 0;
      line3VoluntaryGames = Math.min(line3VoluntaryGames, line3Losses);
      line3VoluntaryLosses =
        typeof saved.line3VoluntaryLosses === 'number' &&
        Number.isFinite(saved.line3VoluntaryLosses)
          ? Math.max(0, Math.floor(saved.line3VoluntaryLosses))
          : 0;
      line3VoluntaryLosses = Math.min(line3VoluntaryLosses, line3VoluntaryGames);
      line3VoluntaryRecent =
        line3Games > 0 && Array.isArray(saved.line3VoluntaryRecent)
          ? saved.line3VoluntaryRecent
              .filter((value) => value === 0 || value === 1)
              .slice(-100)
          : [];
    } else {
      // Old checkpoints did not record whether a line3 loss was forced.
      line3VoluntaryGames = 0;
      line3VoluntaryLosses = 0;
      line3VoluntaryRecent = [];
    }
    cellMoves = restoreCellCounters(saved.cellMoves);
    cellLosses = restoreCellCounters(saved.cellLosses);
    for (let cell = 0; cell < BOARD_SIZE; cell += 1) {
      cellLosses[cell] = Math.min(cellLosses[cell], cellMoves[cell]);
    }
    valueBins = restoreCalibration(saved.valueBins);
    lengths = saved.lengths.slice(-CONFIG.lengthWindow);
    lastLosses =
      saved.policyLoss !== null && saved.valueLoss !== null
        ? { policy: saved.policyLoss, value: saved.valueLoss }
        : null;
    evalWinRate = evalChanged ? null : saved.evalWinRate;
    const savedArenaGames =
      typeof saved.arenaGamesPlayed === 'number' && Number.isFinite(saved.arenaGamesPlayed)
        ? Math.max(0, Math.floor(saved.arenaGamesPlayed))
        : 0;
    const savedArenaScore =
      typeof saved.arenaScore === 'number' &&
      Number.isFinite(saved.arenaScore) &&
      saved.arenaScore >= 0 &&
      saved.arenaScore <= 1
        ? saved.arenaScore
        : null;
    const savedArenaReferenceGame =
      typeof saved.arenaScoreReferenceGame === 'number' &&
      Number.isInteger(saved.arenaScoreReferenceGame) &&
      saved.arenaScoreReferenceGame > 0
        ? saved.arenaScoreReferenceGame
        : null;
    if (
      !legacyArena &&
      savedArenaGames === CONFIG.arenaGames &&
      savedArenaScore !== null &&
      savedArenaReferenceGame !== null
    ) {
      arenaScore = savedArenaScore;
      arenaGamesPlayed = savedArenaGames;
      arenaScoreReferenceGame = savedArenaReferenceGame;
    } else {
      arenaScore = null;
      arenaGamesPlayed = 0;
      arenaScoreReferenceGame = null;
    }
    arenaElo =
      typeof saved.arenaElo === 'number' && Number.isFinite(saved.arenaElo)
        ? saved.arenaElo
        : null;
    referenceElo =
      typeof saved.referenceElo === 'number' && Number.isFinite(saved.referenceElo)
        ? saved.referenceElo
        : CONFIG.arenaInitialElo;
    lastResult = saved.lastResult;
    lastResultWinner = saved.lastResultWinner;
    referenceNet = null;
    referenceGame = 0;
    arenaPromotions = [];

    buffer = [];
    if (Array.isArray(saved.buffer)) {
      for (const sample of saved.buffer) {
        const restored = restoreTrainingExample(sample);
        if (restored) buffer.push(restored);
      }
      if (buffer.length > CONFIG.maxBuffer) {
        buffer = buffer.slice(-CONFIG.maxBuffer);
      }
    }

    validationSet = [];
    if (Array.isArray(saved.validation)) {
      for (const sample of saved.validation) {
        const restored = restoreValidationSample(sample);
        if (restored) validationSet.push(restored);
      }
      validationSet = validationSet.slice(0, CONFIG.validationSize);
    }
    validationGame =
      typeof saved.validationGame === 'number' && Number.isFinite(saved.validationGame)
        ? saved.validationGame
        : validationSet.length > 0
          ? saved.games
          : null;
    validationLosses =
      typeof saved.validationPolicyLoss === 'number' &&
      Number.isFinite(saved.validationPolicyLoss) &&
      typeof saved.validationValueLoss === 'number' &&
      Number.isFinite(saved.validationValueLoss)
                ? { policy: saved.validationPolicyLoss, value: saved.validationValueLoss }
        : null;

    const optimizerStep = net.exportOptimizer().stepCount;
    const missingBuffer = saved.games > 0 && buffer.length === 0;
    const missingAdam = saved.steps > 0 && optimizerStep === 0;
    const resumeNotes = [
      missingBuffer ? 'buffer absent' : '',
      missingAdam ? 'Adam réinitialisé' : '',
      line3Reset ? 'line3 volontaires remis à zéro' : '',
    ].filter(Boolean);
    resumeWarning =
      resumeNotes.length > 0
        ? `Reprise : ${resumeNotes.join(
            ' · ',
          )}. Les compteurs concernés repartent de zéro ; réinitialisez pour repartir propre.`
        : null;

    if (saved.referenceWeights && saved.referenceWeights.length > 0) {
      const reference = new PolicyValueNet();
      if (reference.importWeights(saved.referenceWeights)) {
        referenceNet = reference;
        migrated = migrated || reference.migratedFromLegacy;
        referenceGame =
          typeof saved.referenceGame === 'number' ? saved.referenceGame : saved.games;
        if (Array.isArray(saved.arenaPromotions)) {
          arenaPromotions = saved.arenaPromotions.filter(
            (game) => Number.isInteger(game) && game > 0,
          );
        }
      }
    }

    if (!referenceNet) {
      arenaScore = null;
      arenaGamesPlayed = 0;
      arenaScoreReferenceGame = null;
      arenaElo = null;
      referenceElo = CONFIG.arenaInitialElo;
      referenceGame = 0;
    }
    if (legacyArena) arenaPromotions = [];

    points = saved.points
      .filter((point) => point.game > 0)
      .map((point) => {
        const arenaGames = point.arenaGamesPlayed ?? null;
        return {
          ...point,
          valPolicyLoss: point.valPolicyLoss ?? null,
          valValueLoss: point.valValueLoss ?? null,
          evalWinRate: evalChanged ? null : point.evalWinRate,
          // Scores from the older sliding reference have no sample count and
          // must not be mixed into the cumulative curve.
          arenaScore:
            !legacyArena && arenaGames !== null && arenaGames > 0
              ? point.arenaScore ?? null
              : null,
          arenaGamesPlayed: legacyArena ? null : arenaGames,
        };
      });
    recent = saved.recent.slice(0, 30);

    post({
      type: 'restored',
      metrics: currentMetrics(),
      points,
      recent,
      savedAt: saved.savedAt,
    });
    const notes: string[] = [];
    if (legacyInput) notes.push('entrée 3 → 7 plans');
    if (migrated && !legacyInput) notes.push('tête de valeur 32 → 48');
    if (missingBuffer) notes.push('buffer absent');
    if (missingAdam) notes.push('Adam réinitialisé');
    if (line3Reset) notes.push('line3 volontaires remis à zéro');
    if (!missingAdam && buffer.length > 0) notes.push(`buffer ${buffer.length} positions`);
    if (saved.optimizer && !optimizerRestored) notes.push('optimiseur réinitialisé');
    if (evalChanged) notes.push('adversaire d’évaluation : bot fixe, courbe remise à zéro');
    post({
      type: 'activity',
      text:
        notes.length > 0
          ? `Modèle restauré · partie ${games} · ${notes.join(' · ')}`
          : `Modèle restauré · partie ${games} · ${steps} pas`,
    });
  } catch {
    // A damaged checkpoint must never block a fresh run.
  }
}

const ready = restoreCheckpoint();

async function runGame(mySession: number): Promise<void> {
  const gameNumber = games + 1;

  post({ type: 'activity', text: 'Auto-jeu en cours…' });
  // Alternate the first colour, and open at random now and then, so the games
  // do not all follow the same line.
  const startingPlayer: 1 | 2 = gameNumber % 2 === 1 ? 1 : 2;
  sendLive(createBoard(), gameNumber, startingPlayer, 0, null);

  const simulations = CONFIG.simulations[speed];
  const game = playSelfPlayGame(
    net,
    simulations,
    (live) => {
      sendLive(live.board, gameNumber, live.turn, live.moveNumber, live.lastMove);
    },
    { startingPlayer, randomOpening: Math.random() < 0.2, gameNumber },
  );

  if (session !== mySession) return;

  const winner = game.result.winner;
  sendLive(
    game.board,
    gameNumber,
    winner === 1 ? 2 : 1,
    game.moves.length,
    game.moves.length > 0 ? game.moves[game.moves.length - 1] : null,
    true,
    winner,
  );

  if (winner === null) draws += 1;
  else if (winner === 1) blackWins += 1;
  else blueWins += 1;

  firstPlayerGames += 1;
  if (winner === startingPlayer) firstPlayerWins += 1;

  lastResult = resultText(winner, game.moves.length);
  lastResultWinner = winner;

  const line3Loss = game.result.reason === 'line3';
  const line3Voluntary =
    line3Loss && game.result.winner !== null
      ? isVoluntaryLine3Loss(
          game.board,
          game.moves[game.moves.length - 1],
          game.result.winner,
        )
      : false;

  line3Games += 1;
  if (line3Loss) {
    line3Losses += 1;
    line3VoluntaryGames += 1;
    if (line3Voluntary) line3VoluntaryLosses += 1;
  }
  line3Recent.push(line3Loss ? 1 : 0);
  if (line3Recent.length > 100) line3Recent.shift();
  line3VoluntaryRecent.push(line3Voluntary ? 1 : 0);
  if (line3VoluntaryRecent.length > 100) line3VoluntaryRecent.shift();

  for (const move of game.moves) cellMoves[move] += 1;
  if (line3Loss) cellLosses[game.moves[game.moves.length - 1]] += 1;

  for (let bin = 0; bin < valueBins.length; bin += 1) {
    const source = game.calibration[bin];
    if (!source) continue;
    valueBins[bin].count += source.count;
    valueBins[bin].predictedSum += source.predictedSum;
    valueBins[bin].outcomeSum += source.outcomeSum;
  }

  lengths.push(game.moves.length);
  if (lengths.length > CONFIG.lengthWindow) lengths.shift();

  games += 1;

  buffer.push(...game.examples);
  if (buffer.length > CONFIG.maxBuffer) {
    buffer.splice(0, buffer.length - CONFIG.maxBuffer);
  }
  captureValidationSet();

  let trained = false;

  if (buffer.length >= CONFIG.minBuffer) {
    let policyTotal = 0;
    let valueTotal = 0;
    const count = CONFIG.trainSteps[speed];
    const learningRate =
      CONFIG.learningRate / Math.sqrt(1 + games / CONFIG.learningRateHorizon);

    for (let step = 0; step < count; step += 1) {
      const losses = net.trainBatch(drawBatch(), learningRate);
      policyTotal += losses.policyLoss;
      valueTotal += losses.valueLoss;
      steps += 1;
    }

    lastLosses = {
      policy: policyTotal / count,
      value: valueTotal / count,
    };
    trained = true;
  }

  let validationEvaluated = false;

  if (validationSet.length > 0 && games % CONFIG.validationEvery === 0) {
    const losses = net.measureBatch(validationSet);
    validationLosses = { policy: losses.policyLoss, value: losses.valueLoss };
    validationEvaluated = true;
  }

  await yieldToLoop();

  if (session !== mySession) return;

  let evaluated = false;

  if (games % CONFIG.evalEvery === 0) {
    post({ type: 'activity', text: 'Évaluation contre le bot fixe…' });
    let score = 0;

    for (let gameIndex = 0; gameIndex < CONFIG.evalGames; gameIndex += 1) {
      const netColor = gameIndex % 2 === 0 ? 1 : 2;
      score += playEvaluationGame(net, netColor, CONFIG.evalSimulations);
    }

    evalWinRate = score / CONFIG.evalGames;
    evaluated = true;
  }

  let arenaEvaluated = false;

  if (games % CONFIG.arenaEvery === 0) {
    if (!referenceNet) {
      referenceNet = net.clone();
      referenceGame = games;
      referenceElo = CONFIG.arenaInitialElo;
      arenaScore = null;
      arenaGamesPlayed = 0;
      arenaScoreReferenceGame = null;
      arenaElo = referenceElo;
      post({ type: 'activity', text: 'Version de référence enregistrée.' });
    } else {
      post({
        type: 'activity',
        text: `Match de ${CONFIG.arenaGames} parties contre la version de référence…`,
      });
      const played = Math.max(2, Math.floor(CONFIG.arenaGames / 2) * 2);
      const matchScore = playArenaMatch(
        net,
        referenceNet,
        CONFIG.arenaSimulations,
        played,
      );
      const nextElo = eloFromScore(matchScore, referenceElo);
      arenaScore = matchScore;
      arenaGamesPlayed = played;
      arenaScoreReferenceGame = referenceGame;
      arenaElo = nextElo;
      arenaEvaluated = true;

      if (matchScore >= CONFIG.arenaPromotionScore) {
        referenceNet = net.clone();
        referenceGame = games;
        referenceElo = nextElo;
        recordPromotion(games);
        post({
          type: 'activity',
          text: `Nouvelle version de référence : partie ${games}, ${Math.round(
            matchScore * 100,
          )} % sur ${played} parties d’arène · Elo ${referenceElo}.`,
        });
      }
    }
  }

  const point = currentPoint(trained, validationEvaluated, evaluated, arenaEvaluated, {
    winner,
    startingPlayer,
    line3Loss,
    line3Voluntary,
    policyEntropy: game.meanPolicyEntropy,
  });
  points.push(point);

  if (lastResult) {
    recent.unshift({ game: games, text: lastResult, winner });
    if (recent.length > 30) recent.length = 30;
  }

  post({ type: 'metrics', metrics: currentMetrics(), point });

  if (
    games % CONFIG.checkpointEvery === 0 &&
    Date.now() - lastSavedAt >= CONFIG.checkpointMinIntervalMs
  ) {
    void persistCheckpoint();
  }

  if (session !== mySession) return;

  post({ type: 'activity', text: 'Auto-jeu en cours…' });
  await yieldToLoop();
}

async function loop(mySession: number): Promise<void> {
  while (running && session === mySession) {
    await runGame(mySession);
    if (session !== mySession) return;
    await yieldToLoop();
  }

  if (session === mySession && !running) {
    await persistCheckpoint();
    const paused: TrainerStatus = 'paused';
    post({ type: 'status', status: paused });
    post({ type: 'activity', text: 'Entraînement en pause. Progression sauvegardée.' });
  }
}

function enqueue(task: () => Promise<void> | void): Promise<void> {
  queue = queue.then(task).catch(() => {});
  return queue;
}

self.addEventListener('message', (event: MessageEvent<TrainCommand>) => {
  const command = event.data;

  if (command.type === 'speed' && command.speed) {
    speed = command.speed;
    return;
  }

  if (command.type === 'start') {
    void enqueue(async () => {
      await ready;
      if (running) return;
      running = true;
      session += 1;
      const mySession = session;
      post({ type: 'status', status: 'running' });
      post({ type: 'activity', text: 'Auto-jeu en cours…' });
      void loop(mySession);
    });
    return;
  }

  if (command.type === 'pause') {
    running = false;
    void enqueue(async () => {
      await ready;
      await persistCheckpoint();
    });
    return;
  }

  if (command.type === 'save') {
    void enqueue(async () => {
      await ready;
      await persistCheckpoint();
    });
    return;
  }

  if (command.type === 'list-copies') {
    void enqueue(async () => {
      await ready;
      post({ type: 'copies', copies: await listCheckpointCopies() });
    });
    return;
  }

  if (command.type === 'save-copy') {
    const name = command.name;
    void enqueue(async () => {
      await ready;
      if (games === 0) return;
      try {
        const copies = await saveCheckpointCopy(name, snapshot());
        post({ type: 'copies', copies });
        post({
          type: 'activity',
          text: `Copie « ${name.trim().slice(0, 40) || 'Copie'} » enregistrée · partie ${games}`,
        });
      } catch {
        post({ type: 'activity', text: 'La copie n’a pas pu être enregistrée.' });
      }
    });
    return;
  }

  if (command.type === 'restore-copy') {
    const key = command.key;
    void enqueue(async () => {
      await ready;
      if (running) {
        post({
          type: 'activity',
          text: 'Mettez l’entraînement en pause avant de restaurer une copie.',
        });
        return;
      }

      const copy = await loadCheckpointCopy(key);
      if (!copy) {
        post({ type: 'activity', text: 'Copie introuvable ou illisible.' });
        return;
      }

      // The pause save and any automatic save are already in this chain.
      await saving;
      try {
        await saveCheckpoint(copy);
        await savePlayModel({
          savedAt: copy.savedAt,
          games: copy.games,
          inputSize: INPUT_SIZE,
          weights: copy.weights,
        });
        post({ type: 'copy-restored', games: copy.games });
      } catch {
        post({ type: 'activity', text: 'La copie n’a pas pu être restaurée.' });
      }
    });
    return;
  }

  if (command.type === 'reset') {
    void enqueue(async () => {
      await ready;
      running = false;
      session += 1;
      storageGeneration += 1;

      // The clear is queued after any save already in flight; old saves that
      // finish later delete themselves instead of resurrecting the model.
      const clearTask = saving.then(async () => {
        await clearCheckpoint();
        await clearPlayModel();
      });
      saving = clearTask.catch(() => {});
      resetAll();

      let cleared = true;
      try {
        cleared = await Promise.race([
          clearTask.then(() => true).catch(() => false),
          sleep(2000).then(() => false),
        ]);
      } catch {
        cleared = false;
      } finally {
        // The UI must leave its reset state even if storage is blocked.
        post({ type: 'reset' });
        post({ type: 'status', status: 'idle' });
        post({
          type: 'activity',
          text: cleared
            ? 'Prêt à apprendre.'
            : 'Prêt à apprendre. L’ancienne sauvegarde n’a pas pu être effacée.',
        });
        post({
          type: 'metrics',
          metrics: { ...EMPTY_METRICS },
          point: {
            game: 0,
            policyLoss: null,
            valueLoss: null,
            valPolicyLoss: null,
            valValueLoss: null,
            avgLength: null,
            evalWinRate: null,
            arenaScore: null,
            arenaGamesPlayed: null,
          },
        });
      }
    });
  }
});
