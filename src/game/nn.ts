import { BOARD_SIZE } from './yavalath';
import { INPUT_SIZE, isLegal } from './encoding';

const HIDDEN = 128;
const VALUE_HIDDEN = 48;
/** Head size of the checkpoints saved before the value head grew. */
const LEGACY_VALUE_HIDDEN = 32;

const PARAMETER_COUNT =
  HIDDEN * INPUT_SIZE +
  HIDDEN +
  HIDDEN * HIDDEN +
  HIDDEN +
  BOARD_SIZE * HIDDEN +
  BOARD_SIZE +
  VALUE_HIDDEN * HIDDEN +
  VALUE_HIDDEN +
  VALUE_HIDDEN +
  1;

export const NETWORK_INFO = {
  hidden: HIDDEN,
  valueHidden: VALUE_HIDDEN,
  inputSize: INPUT_SIZE,
  policySize: BOARD_SIZE,
  valueSize: 1,
  parameterCount: PARAMETER_COUNT,
} as const;

export interface NetSample {
  x: Float32Array;
  policy: Float32Array;
  value: number;
}

interface Param {
  w: Float32Array;
  g: Float32Array;
  m: Float32Array;
  v: Float32Array;
}

function randn(): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function weights(size: number, std: number): Param {
  const w = new Float32Array(size);
  for (let i = 0; i < size; i += 1) w[i] = randn() * std;
  return {
    w,
    g: new Float32Array(size),
    m: new Float32Array(size),
    v: new Float32Array(size),
  };
}

function bias(size: number): Param {
  return {
    w: new Float32Array(size),
    g: new Float32Array(size),
    m: new Float32Array(size),
    v: new Float32Array(size),
  };
}

/**
 * Small policy/value network trained from scratch in the browser.
 * A shared trunk with a policy head (61 moves) and a value head (win chance).
 */
export class PolicyValueNet {
  private w1 = weights(HIDDEN * INPUT_SIZE, Math.sqrt(2 / INPUT_SIZE));
  private b1 = bias(HIDDEN);
  private w2 = weights(HIDDEN * HIDDEN, Math.sqrt(2 / HIDDEN));
  private b2 = bias(HIDDEN);
  private wp = weights(BOARD_SIZE * HIDDEN, Math.sqrt(1 / HIDDEN) * 0.6);
  private bp = bias(BOARD_SIZE);
  private wv1 = weights(VALUE_HIDDEN * HIDDEN, Math.sqrt(2 / HIDDEN));
  private bv1 = bias(VALUE_HIDDEN);
  private wv2 = weights(VALUE_HIDDEN, Math.sqrt(1 / VALUE_HIDDEN) * 0.6);
  private bv2 = bias(1);

  private h1 = new Float32Array(HIDDEN);
  private h2 = new Float32Array(HIDDEN);
  private hv = new Float32Array(VALUE_HIDDEN);
  private logits = new Float32Array(BOARD_SIZE);
  private probs = new Float32Array(BOARD_SIZE);
  private value = 0;

  private dlogits = new Float32Array(BOARD_SIZE);
  private dh1 = new Float32Array(HIDDEN);
  private dh2 = new Float32Array(HIDDEN);
  private dhv = new Float32Array(VALUE_HIDDEN);
  private dpre = new Float32Array(VALUE_HIDDEN);

  private params: Param[];
  private stepCount = 0;
  /** True when the last import came from a 32-neuron value head. */
  migratedFromLegacy = false;

  constructor() {
    this.params = [
      this.w1,
      this.b1,
      this.w2,
      this.b2,
      this.wp,
      this.bp,
      this.wv1,
      this.bv1,
      this.wv2,
      this.bv2,
    ];
  }

  private forward(x: Float32Array): void {
    for (let out = 0; out < HIDDEN; out += 1) {
      let sum = this.b1.w[out];
      const row = out * INPUT_SIZE;
      for (let i = 0; i < INPUT_SIZE; i += 1) sum += this.w1.w[row + i] * x[i];
      this.h1[out] = sum > 0 ? sum : 0;
    }

    for (let out = 0; out < HIDDEN; out += 1) {
      let sum = this.b2.w[out];
      const row = out * HIDDEN;
      for (let i = 0; i < HIDDEN; i += 1) sum += this.w2.w[row + i] * this.h1[i];
      this.h2[out] = sum > 0 ? sum : 0;
    }

    for (let out = 0; out < BOARD_SIZE; out += 1) {
      let sum = this.bp.w[out];
      const row = out * HIDDEN;
      for (let i = 0; i < HIDDEN; i += 1) sum += this.wp.w[row + i] * this.h2[i];
      this.logits[out] = sum;
    }

    for (let out = 0; out < VALUE_HIDDEN; out += 1) {
      let sum = this.bv1.w[out];
      const row = out * HIDDEN;
      for (let i = 0; i < HIDDEN; i += 1) sum += this.wv1.w[row + i] * this.h2[i];
      this.hv[out] = sum > 0 ? sum : 0;
    }

    let v = this.bv2.w[0];
    for (let i = 0; i < VALUE_HIDDEN; i += 1) v += this.wv2.w[i] * this.hv[i];
    this.value = Math.tanh(v);
  }

  private softmax(x: Float32Array): void {
    let max = -Infinity;

    for (let i = 0; i < BOARD_SIZE; i += 1) {
      if (!isLegal(x, i)) {
        this.probs[i] = 0;
        continue;
      }
      if (this.logits[i] > max) max = this.logits[i];
    }

    if (max === -Infinity) {
      this.probs.fill(0);
      return;
    }

    let sum = 0;
    for (let i = 0; i < BOARD_SIZE; i += 1) {
      if (!isLegal(x, i)) continue;
      const e = Math.exp(this.logits[i] - max);
      this.probs[i] = e;
      sum += e;
    }

    const normalizer = sum > 0 ? sum : 1;
    for (let i = 0; i < BOARD_SIZE; i += 1) {
      if (isLegal(x, i)) this.probs[i] /= normalizer;
    }
  }

  evaluate(x: Float32Array): { policy: Float32Array; value: number } {
    this.forward(x);
    this.softmax(x);
    return { policy: this.probs.slice(), value: this.value };
  }

  trainBatch(samples: NetSample[], learningRate: number): {
    policyLoss: number;
    valueLoss: number;
  } {
    let policyTotal = 0;
    let valueTotal = 0;

    for (const param of this.params) param.g.fill(0);

    for (const sample of samples) {
      this.forward(sample.x);
      this.softmax(sample.x);

      let policyLoss = 0;
      for (let i = 0; i < BOARD_SIZE; i += 1) {
        const target = sample.policy[i];
        if (isLegal(sample.x, i)) {
          this.dlogits[i] = this.probs[i] - target;
          if (target > 0) policyLoss -= target * Math.log(this.probs[i] + 1e-9);
        } else {
          this.dlogits[i] = 0;
        }
      }

      const valueError = this.value - sample.value;
      policyTotal += policyLoss;
      valueTotal += valueError * valueError;

      // Policy head.
      this.dh2.fill(0);
      for (let out = 0; out < BOARD_SIZE; out += 1) {
        const d = this.dlogits[out];
        if (d === 0) continue;
        this.bp.g[out] += d;
        const row = out * HIDDEN;
        for (let i = 0; i < HIDDEN; i += 1) {
          this.wp.g[row + i] += d * this.h2[i];
          this.dh2[i] += this.wp.w[row + i] * d;
        }
      }

      // Value head.
      const dValue = 2 * valueError * (1 - this.value * this.value);
      this.bv2.g[0] += dValue;
      for (let i = 0; i < VALUE_HIDDEN; i += 1) {
        this.wv2.g[i] += dValue * this.hv[i];
        this.dhv[i] = this.wv2.w[i] * dValue;
      }
      for (let out = 0; out < VALUE_HIDDEN; out += 1) {
        const d = this.hv[out] > 0 ? this.dhv[out] : 0;
        this.dpre[out] = d;
        this.bv1.g[out] += d;
        const row = out * HIDDEN;
        for (let i = 0; i < HIDDEN; i += 1) {
          this.wv1.g[row + i] += d * this.h2[i];
          this.dh2[i] += this.wv1.w[row + i] * d;
        }
      }

      // Second hidden layer.
      this.dh1.fill(0);
      for (let out = 0; out < HIDDEN; out += 1) {
        const d = this.h2[out] > 0 ? this.dh2[out] : 0;
        this.b2.g[out] += d;
        const row = out * HIDDEN;
        for (let i = 0; i < HIDDEN; i += 1) {
          this.w2.g[row + i] += d * this.h1[i];
          this.dh1[i] += this.w2.w[row + i] * d;
        }
      }

      // First hidden layer.
      for (let out = 0; out < HIDDEN; out += 1) {
        const d = this.h1[out] > 0 ? this.dh1[out] : 0;
        if (d === 0) continue;
        this.b1.g[out] += d;
        const row = out * INPUT_SIZE;
        for (let i = 0; i < INPUT_SIZE; i += 1) {
          if (sample.x[i] !== 0) this.w1.g[row + i] += d * sample.x[i];
        }
      }
    }

    this.applyGradients(learningRate, samples.length);

    return {
      policyLoss: policyTotal / Math.max(1, samples.length),
      valueLoss: valueTotal / Math.max(1, samples.length),
    };
  }

  /** A frozen copy with the same weights, for the arena reference. */
  clone(): PolicyValueNet {
    const copy = new PolicyValueNet();
    copy.importWeights(this.exportWeights());
    return copy;
  }

  /** Copies used for checkpoints, in the fixed parameter order. */
  exportWeights(): Float32Array[] {
    return this.params.map((param) => param.w.slice());
  }

  importWeights(weights: ReadonlyArray<ArrayLike<number>>): boolean {
    this.migratedFromLegacy = false;

    if (this.copyWeights(weights)) return true;
    if (!this.copyLegacyValueHead(weights)) return false;

    this.migratedFromLegacy = true;
    return true;
  }

  private copyWeights(weights: ReadonlyArray<ArrayLike<number>>): boolean {
    if (weights.length !== this.params.length) return false;

    for (let i = 0; i < this.params.length; i += 1) {
      if (weights[i].length !== this.params[i].w.length) return false;
    }

    for (let i = 0; i < this.params.length; i += 1) {
      this.params[i].w.set(weights[i]);
    }

    this.resetOptimizer();
    return true;
  }

  /**
   * Keeps a checkpoint saved with the 32-neuron value head: the trunk and the
   * policy head are copied, the learned value neurons are kept, and the 16 new
   * neurons start with small weights so the next steps can train them.
   */
  private copyLegacyValueHead(weights: ReadonlyArray<ArrayLike<number>>): boolean {
    const legacySizes = [
      HIDDEN * INPUT_SIZE,
      HIDDEN,
      HIDDEN * HIDDEN,
      HIDDEN,
      BOARD_SIZE * HIDDEN,
      BOARD_SIZE,
      LEGACY_VALUE_HIDDEN * HIDDEN,
      LEGACY_VALUE_HIDDEN,
      LEGACY_VALUE_HIDDEN,
      1,
    ];

    if (weights.length !== legacySizes.length) return false;
    for (let i = 0; i < legacySizes.length; i += 1) {
      if (weights[i].length !== legacySizes[i]) return false;
    }

    for (let i = 0; i < 6; i += 1) this.params[i].w.set(weights[i]);

    this.wv1.w.fill(0);
    this.wv1.w.set(weights[6], 0);
    for (let i = LEGACY_VALUE_HIDDEN * HIDDEN; i < VALUE_HIDDEN * HIDDEN; i += 1) {
      this.wv1.w[i] = randn() * 0.01;
    }

    this.bv1.w.fill(0);
    this.bv1.w.set(weights[7], 0);
    for (let i = LEGACY_VALUE_HIDDEN; i < VALUE_HIDDEN; i += 1) {
      this.bv1.w[i] = randn() * 0.01;
    }

    this.wv2.w.fill(0);
    this.wv2.w.set(weights[8], 0);
    for (let i = LEGACY_VALUE_HIDDEN; i < VALUE_HIDDEN; i += 1) {
      this.wv2.w[i] = randn() * 0.01;
    }

    this.bv2.w.set(weights[9]);
    this.resetOptimizer();
    return true;
  }

  private resetOptimizer(): void {
    for (const param of this.params) {
      param.m.fill(0);
      param.v.fill(0);
    }
    this.stepCount = 0;
  }

  /** Losses on fixed samples, with no gradient step and no optimiser update. */
  measureBatch(samples: NetSample[]): { policyLoss: number; valueLoss: number } {
    let policyTotal = 0;
    let valueTotal = 0;

    for (const sample of samples) {
      this.forward(sample.x);
      this.softmax(sample.x);

      for (let i = 0; i < BOARD_SIZE; i += 1) {
        const target = sample.policy[i];
        if (target > 0 && isLegal(sample.x, i)) {
          policyTotal -= target * Math.log(this.probs[i] + 1e-9);
        }
      }

      const error = this.value - sample.value;
      valueTotal += error * error;
    }

    const count = Math.max(1, samples.length);
    return { policyLoss: policyTotal / count, valueLoss: valueTotal / count };
  }

  private applyGradients(learningRate: number, batchSize: number): void {
    const count = Math.max(1, batchSize);
    let norm = 0;
    for (const param of this.params) {
      for (let i = 0; i < param.g.length; i += 1) norm += param.g[i] * param.g[i];
    }
    norm = Math.sqrt(norm) / count;
    const clip = norm > 5 ? 5 / norm : 1;

    this.stepCount += 1;
    const bias1 = 1 - Math.pow(0.9, this.stepCount);
    const bias2 = 1 - Math.pow(0.999, this.stepCount);

    for (const param of this.params) {
      for (let i = 0; i < param.w.length; i += 1) {
        const g = (param.g[i] / count) * clip;
        param.m[i] = 0.9 * param.m[i] + 0.1 * g;
        param.v[i] = 0.999 * param.v[i] + 0.001 * g * g;
        const mHat = param.m[i] / bias1;
        const vHat = param.v[i] / bias2;
        param.w[i] -= learningRate * (mHat / (Math.sqrt(vHat) + 1e-8));
      }
    }
  }

}
