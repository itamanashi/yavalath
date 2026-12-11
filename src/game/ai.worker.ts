import { chooseMove } from './ai';
import type { Player } from './yavalath';

interface SearchRequest {
  id: number;
  board: Uint8Array;
  player: Player;
  timeMs: number;
}

interface SearchResponse {
  id: number;
  move: number;
  player: Player;
}

self.addEventListener('message', (event: MessageEvent<SearchRequest>) => {
  const { id, board, player, timeMs } = event.data;
  const move = chooseMove(board, player, timeMs);
  (self.postMessage as (message: SearchResponse) => void)({ id, move, player });
});
