import { BOARD_SIZE } from '../game/yavalath';
import { PolicyValueNet } from '../game/nn';
import { playArenaGame } from '../game/selfplay';
import { loadCheckpointCopy } from './checkpoint';
import { TRAINING_CONFIG } from './config';
import type { ArenaCommand, ArenaEvent } from './types';

/** A stop or a new match invalidates the run that is still in flight. */
let runId = 0;

function post(event: ArenaEvent): void {
  (self.postMessage as (message: ArenaEvent) => void)(event);
}

async function loadNet(key: string): Promise<PolicyValueNet> {
  const copy = await loadCheckpointCopy(key);
  if (!copy) throw new Error('Copie introuvable. Elle a peut-être été supprimée.');
  const net = new PolicyValueNet();
  if (!net.importWeights(copy.weights)) {
    throw new Error('Les poids de cette copie ne sont pas lisibles.');
  }
  return net;
}

/** Let queued commands (stop, new match) run between two games. */
function nextTick(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/** Two different stones, so each pair of games starts differently. */
function randomOpening(): number[] {
  const first = Math.floor(Math.random() * BOARD_SIZE);
  let second = Math.floor(Math.random() * BOARD_SIZE);
  while (second === first) second = Math.floor(Math.random() * BOARD_SIZE);
  return [first, second];
}

/**
 * Each opening is played twice, once with each colour. The score is from the
 * point of view of model A: a win is one point, a draw is half a point.
 */
async function run(
  command: Extract<ArenaCommand, { type: 'start' }>,
  id: number,
): Promise<void> {
  const [netA, netB] = await Promise.all([loadNet(command.keyA), loadNet(command.keyB)]);
  if (id !== runId) return;
  const total = Math.max(2, Math.floor(command.games / 2) * 2);
  const simulations = TRAINING_CONFIG.arenaSimulations;
  let winsA = 0;
  let draws = 0;
  let winsB = 0;
  let played = 0;

  const report = (type: 'progress' | 'done'): void => {
    if (id !== runId) return;
    post({ type, played, total, winsA, draws, winsB });
  };

  for (let pair = 0; pair < total / 2; pair += 1) {
    await nextTick();
    if (id !== runId) return;
    const opening = randomOpening();

    const asBlack = playArenaGame(netA, netB, simulations, opening);
    if (asBlack === null) draws += 1;
    else if (asBlack === 1) winsA += 1;
    else winsB += 1;
    played += 1;
    report('progress');
    await nextTick();
    if (id !== runId) return;

    const asBlue = playArenaGame(netB, netA, simulations, opening);
    if (asBlue === null) draws += 1;
    else if (asBlue === 2) winsA += 1;
    else winsB += 1;
    played += 1;
    report('progress');
  }

  report('done');
}

self.onmessage = (event: MessageEvent<ArenaCommand>) => {
  const command = event.data;
  if (command.type === 'stop') {
    runId += 1;
    return;
  }
  if (command.type !== 'start') return;

  const id = (runId += 1);
  run(command, id).catch((error: unknown) => {
    if (id !== runId) return;
    post({
      type: 'error',
      message: error instanceof Error ? error.message : 'Le match s’est arrêté.',
    });
  });
};
