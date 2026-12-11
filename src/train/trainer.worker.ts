import { BOARD_SIZE, createBoard } from '../game/yavalath';
import { PolicyValueNet, type NetSample } from '../game/nn';
import { INPUT_SIZE } from '../game/encoding';
import {
  accumulateArenaScore,
  playArenaMatch,
  playEvaluationGame,
  playSelfPlayGame,
  type TrainingExample,
} from '../game/selfplay';
import { SYMMETRY_COUNT, symmetrySample } from '../game/symmetry';
import { TRAINING_CONFIG } from './config';
import {
  clearCheckpoint,
  loadCheckpoint,
  saveCheckpoint,
  type ArenaSample,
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
let line3Losses = 0;
let line3Games = 0;
let line3Recent: number[] = [];
let lengths: number[] = [];
let lastLosses: { policy: number; value: number } | null = null;
let validationSet: NetSample[] = [];
let validationLosses: { policy: number; value: number } | null = null;
let evalWinRate: number | null = null;
let arenaScore: number | null = null;
let arenaGamesPlayed = 0;
let referenceNet: PolicyValueNet | null = null;
let referenceGame = 0;
let arenaRecent: ArenaSample[] = [];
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
    referenceGame: referenceNet ? referenceGame : null,
    arenaPromotions: arenaPromotions.slice(),
    avgLength: average,
    blackWins,
    blueWins,
    draws,
    line3Losses,
    line3Games,
    line3RecentLosses: line3Recent.reduce((sum, value) => sum + value, 0),
    line3RecentGames: line3Recent.length,
    lastResult,
    lastResultWinner,
  };
}

function currentPoint(
  trainedThisGame: boolean,
  validationEvaluatedThisGame: boolean,
  evaluatedThisGame: boolean,
  arenaEvaluatedThisGame: boolean,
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
    avgLength: average,
    evalWinRate: evaluatedThisGame ? evalWinRate : null,
    arenaScore: arenaEvaluatedThisGame ? arenaScore : null,
    arenaGamesPlayed: arenaEvaluatedThisGame ? arenaGamesPlayed : null,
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
  line3Losses = 0;
  line3Games = 0;
  line3Recent = [];
  lengths = [];
  lastLosses = null;
  validationSet = [];
  validationLosses = null;
  evalWinRate = null;
  arenaScore = null;
  arenaGamesPlayed = 0;
  referenceNet = null;
  referenceGame = 0;
  arenaRecent = [];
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

/** Freezes a random part of the buffer and removes it from training for good. */
function captureValidationSet(): void {
  if (validationSet.length > 0) return;
  if (games < CONFIG.validationStartGame || buffer.length < CONFIG.validationMinBuffer) return;

  const picked = new Set<number>();
  const count = Math.min(CONFIG.validationSize, buffer.length);
  while (picked.size < count) {
    picked.add(Math.floor(Math.random() * buffer.length));
  }

  validationSet = [...picked].map((index) => buffer[index]);
  buffer = buffer.filter((_, index) => !picked.has(index));
}

function snapshot(): CheckpointSnapshot {
  return {
    savedAt: Date.now(),
    games,
    steps,
    blackWins,
    blueWins,
    draws,
    line3Losses,
    line3Games,
    line3Recent: line3Recent.slice(),
    lengths: lengths.slice(),
    evalWinRate,
    arenaScore,
    arenaGamesPlayed,
    policyLoss: lastLosses?.policy ?? null,
    valueLoss: lastLosses?.value ?? null,
    lastResult,
    lastResultWinner,
    referenceGame,
    arenaRecent: arenaRecent.slice(),
    arenaPromotions: arenaPromotions.slice(),
    points: points.slice(),
    recent: recent.slice(),
    weights: net.exportWeights(),
    referenceWeights: referenceNet ? referenceNet.exportWeights() : null,
    validation: validationSet,
    evalOpponent: 'bot',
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
    try {
      await saveCheckpoint(data);
      lastSavedAt = Date.now();
      if (generation !== storageGeneration) {
        // A reset happened while this save was in flight: delete its snapshot.
        await clearCheckpoint().catch(() => {});
        return;
      }
      post({ type: 'checkpoint', game: savedGame, savedAt });
    } catch {
      // Private mode or a full disk: keep training, just skip this save.
    }
  });

  return saving;
}

async function restoreCheckpoint(): Promise<void> {
  try {
    const saved = await loadCheckpoint();
    if (!saved) return;
    if (!net.importWeights(saved.weights)) return;
    let migrated = net.migratedFromLegacy;
    // Old checkpoints were evaluated against random play. The curves are not
    // comparable, so the evaluation history starts again with the fixed bot.
    const evalChanged = saved.evalOpponent !== 'bot';

    games = saved.games;
    steps = saved.steps;
    blackWins = saved.blackWins;
    blueWins = saved.blueWins;
    draws = saved.draws;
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
    lengths = saved.lengths.slice(-CONFIG.lengthWindow);
    lastLosses =
      saved.policyLoss !== null && saved.valueLoss !== null
        ? { policy: saved.policyLoss, value: saved.valueLoss }
        : null;
    evalWinRate = evalChanged ? null : saved.evalWinRate;
    arenaScore = null;
    arenaGamesPlayed = 0;
    lastResult = saved.lastResult;
    lastResultWinner = saved.lastResultWinner;
    referenceNet = null;
    referenceGame = 0;
    arenaRecent = [];
    arenaPromotions = [];
    if (Array.isArray(saved.validation)) {
      validationSet = saved.validation
        .filter(
          (sample) =>
            sample &&
            sample.x?.length === INPUT_SIZE &&
            sample.policy?.length === BOARD_SIZE &&
            Number.isFinite(sample.value),
        )
        .slice(0, CONFIG.validationSize)
        .map((sample) => ({ x: sample.x, policy: sample.policy, value: sample.value }));
    }
    if (saved.referenceWeights && saved.referenceWeights.length > 0) {
      const reference = new PolicyValueNet();
      if (reference.importWeights(saved.referenceWeights)) {
        referenceNet = reference;
        migrated = migrated || reference.migratedFromLegacy;
        referenceGame =
          typeof saved.referenceGame === 'number' ? saved.referenceGame : saved.games;
        const savedGames =
          typeof saved.arenaGamesPlayed === 'number' &&
          Number.isFinite(saved.arenaGamesPlayed)
            ? Math.max(0, Math.floor(saved.arenaGamesPlayed))
            : 0;
        if (
          savedGames > 0 &&
          typeof saved.arenaScore === 'number' &&
          Number.isFinite(saved.arenaScore) &&
          saved.arenaScore >= 0 &&
          saved.arenaScore <= 1
        ) {
          arenaScore = saved.arenaScore;
          arenaGamesPlayed = savedGames;
        }
        if (Array.isArray(saved.arenaRecent)) {
          arenaRecent = saved.arenaRecent.filter(
            (sample) =>
              Number.isFinite(sample.points) &&
              Number.isFinite(sample.games) &&
              sample.games > 0 &&
              sample.points >= 0 &&
              sample.points <= sample.games,
          );
        }
        if (Array.isArray(saved.arenaPromotions)) {
          arenaPromotions = saved.arenaPromotions.filter(
            (game) => Number.isInteger(game) && game > 0,
          );
        }
      }
    }

    // A saved score over a full window already proves the current net is above
    // the promotion threshold: it becomes the new reference. The recent window
    // wins over the cumulative score when both are available.
    const restoredWindowGames = arenaRecent.reduce((sum, sample) => sum + sample.games, 0);
    const restoredWindowPoints = arenaRecent.reduce((sum, sample) => sum + sample.points, 0);
    const restoredScore =
      restoredWindowGames >= CONFIG.arenaWindowGames
        ? restoredWindowPoints / restoredWindowGames
        : arenaScore !== null && arenaGamesPlayed >= CONFIG.arenaWindowGames
          ? arenaScore
          : null;
    if (
      referenceNet &&
      restoredScore !== null &&
      restoredScore >= CONFIG.arenaPromotionScore
    ) {
      referenceNet = net.clone();
      referenceGame = games;
      arenaScore = null;
      arenaGamesPlayed = 0;
      arenaRecent = [];
      recordPromotion(games);
      post({
        type: 'activity',
        text: `Nouvelle version de référence : partie ${games}.`,
      });
    }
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
            arenaGames !== null && arenaGames > 0 ? point.arenaScore ?? null : null,
          arenaGamesPlayed: arenaGames,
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
    if (migrated) notes.push('tête de valeur 32 → 48');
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
    { startingPlayer, randomOpening: Math.random() < 0.2 },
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

  lastResult = resultText(winner, game.moves.length);
  lastResultWinner = winner;

  const line3Loss = game.result.reason === 'line3';
  line3Games += 1;
  if (line3Loss) line3Losses += 1;
  line3Recent.push(line3Loss ? 1 : 0);
  if (line3Recent.length > 100) line3Recent.shift();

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
      // One fixed reference: the score stays comparable from one arena to the next.
      referenceNet = net.clone();
      referenceGame = games;
      arenaScore = null;
      arenaGamesPlayed = 0;
      post({ type: 'activity', text: 'Version de référence enregistrée.' });
    } else {
      post({ type: 'activity', text: 'Évaluation contre la version de référence…' });
      const played = Math.max(2, Math.floor(CONFIG.arenaGames / 2) * 2);
      const matchScore = playArenaMatch(
        net,
        referenceNet,
        CONFIG.arenaSimulations,
        played,
      );
      const total = accumulateArenaScore(
        arenaScore,
        arenaGamesPlayed,
        matchScore,
        played,
      );
      arenaScore = total.score;
      arenaGamesPlayed = total.games;
      arenaEvaluated = true;

      arenaRecent.push({ points: matchScore * played, games: played });
      let windowGames = arenaRecent.reduce((sum, sample) => sum + sample.games, 0);
      while (windowGames > CONFIG.arenaWindowGames && arenaRecent.length > 1) {
        windowGames -= arenaRecent[0].games;
        arenaRecent.shift();
      }
      if (windowGames >= CONFIG.arenaWindowGames) {
        const windowPoints = arenaRecent.reduce((sum, sample) => sum + sample.points, 0);
        const windowScore = windowPoints / windowGames;
        if (windowScore >= CONFIG.arenaPromotionScore) {
          referenceNet = net.clone();
          referenceGame = games;
          arenaScore = null;
          arenaGamesPlayed = 0;
          arenaRecent = [];
          recordPromotion(games);
          post({
            type: 'activity',
            text: `Nouvelle version de référence : partie ${games}, ${Math.round(
              windowScore * 100,
            )} % sur ${windowGames} parties d’arène.`,
          });
        }
      }
    }
  }

  const point = currentPoint(trained, validationEvaluated, evaluated, arenaEvaluated);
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
