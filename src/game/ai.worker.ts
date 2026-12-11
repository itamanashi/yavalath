import { chooseMove } from './ai';
import { PolicyValueNet } from './nn';
import { chooseFromCounts, search } from './selfplay';
import { loadCheckpoint, loadPlayModel } from '../train/checkpoint';
import type { Player } from './yavalath';

interface SearchRequest {
  type?: 'search';
  id: number;
  board: Uint8Array;
  player: Player;
  timeMs: number;
  lastMove?: number | null;
}

interface RefreshRequest {
  type: 'refresh';
}

type WorkerRequest = SearchRequest | RefreshRequest;

interface SearchResponse {
  id: number;
  move: number;
  player: Player;
  engine: 'net' | 'mcts';
}

let playNet: PolicyValueNet | null = null;
let loading: Promise<void> | null = null;

async function refreshNet(): Promise<void> {
  if (loading) return loading;

  loading = (async () => {
    try {
      const saved = await loadPlayModel();
      if (saved) {
        const candidate = new PolicyValueNet();
        if (candidate.importWeights(saved.weights)) {
          playNet = candidate;
          return;
        }
      }

      // First run after an update: the small play model does not exist yet.
      // Read the full checkpoint once; the next save writes the small copy.
      const checkpoint = await loadCheckpoint();
      if (!checkpoint) return;
      const candidate = new PolicyValueNet();
      if (candidate.importWeights(checkpoint.weights)) playNet = candidate;
    } catch {
      // Keep the previous net, or use the fallback search.
    } finally {
      loading = null;
    }
  })();

  return loading;
}

void refreshNet();

self.addEventListener('message', async (event: MessageEvent<WorkerRequest>) => {
  if (event.data.type === 'refresh') {
    await refreshNet();
    return;
  }

  const { id, board, player, timeMs, lastMove = null } = event.data;

  if (!playNet) await refreshNet();

  let move = -1;
  let engine: 'net' | 'mcts' = 'mcts';

  if (playNet) {
    const simulations = Math.max(64, Math.min(192, Math.round(timeMs / 8)));
    const { counts } = search(playNet, board, player, lastMove, simulations, false);
    move = chooseFromCounts(counts, board, 0);
    engine = 'net';
  }

  if (move < 0) {
    move = chooseMove(board, player, timeMs);
    engine = 'mcts';
  }

  (self.postMessage as (message: SearchResponse) => void)({
    id,
    move,
    player,
    engine,
  });
});
