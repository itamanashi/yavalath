import { BOARD_SIZE, CELLS, cellIndex } from './yavalath';
import { INPUT_PLANES } from './encoding';
import type { TrainingExample } from './selfplay';

export const SYMMETRY_COUNT = 12;

/**
 * The Yavalath board is a regular hexagon: 6 rotations and 6 reflections.
 * Training on all 12 copies of each position doubles the free data compared
 * with rotations alone.
 */
function buildSymmetries(): Int16Array[] {
  const symmetries: Int16Array[] = [];

  for (let mirror = 0; mirror < 2; mirror += 1) {
    for (let turn = 0; turn < 6; turn += 1) {
      const permutation = new Int16Array(BOARD_SIZE);

      for (const cell of CELLS) {
        let q = cell.q;
        let r = cell.r;

        // Reflection across the horizontal axis: (q, r) -> (q + r, -r).
        if (mirror === 1) {
          const mirrorQ = q + r;
          const mirrorR = -r;
          q = mirrorQ;
          r = mirrorR;
        }

        for (let step = 0; step < turn; step += 1) {
          const nextQ = -r;
          const nextR = q + r;
          q = nextQ;
          r = nextR;
        }

        permutation[cell.index] = cellIndex(q, r);
      }

      symmetries.push(permutation);
    }
  }

  return symmetries;
}

export const SYMMETRIES = buildSymmetries();

export function symmetrySample(
  sample: TrainingExample,
  symmetry: number,
): TrainingExample {
  const index = ((symmetry % SYMMETRY_COUNT) + SYMMETRY_COUNT) % SYMMETRY_COUNT;
  if (index === 0) return sample;

  const permutation = SYMMETRIES[index];
  const x = new Float32Array(sample.x.length);
  const policy = new Float32Array(sample.policy.length);

  for (let cell = 0; cell < BOARD_SIZE; cell += 1) {
    const target = permutation[cell];
    for (let plane = 0; plane < INPUT_PLANES; plane += 1) {
      x[plane * BOARD_SIZE + target] = sample.x[plane * BOARD_SIZE + cell];
    }
    policy[target] = sample.policy[cell];
  }

  return {
    x,
    policy,
    value: sample.value,
    player: sample.player,
    game: sample.game,
  };
}
