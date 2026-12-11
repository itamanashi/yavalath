import assert from 'node:assert/strict';
import { createServer } from 'vite';

const server = await createServer({
  server: { middlewareMode: true },
  appType: 'custom',
  logLevel: 'error',
  // No browser client here: skip the dependency pre-scan, which would
  // otherwise keep running while the server closes and print a noisy error.
  optimizeDeps: { noDiscovery: true },
});

try {
  const { BOARD_SIZE, CELLS, RAY, cellIndex, createBoard } = await server.ssrLoadModule(
    '/src/game/yavalath.ts',
  );
  const { SYMMETRIES, SYMMETRY_COUNT, symmetrySample } = await server.ssrLoadModule(
    '/src/game/symmetry.ts',
  );
  const { PolicyValueNet } = await server.ssrLoadModule('/src/game/nn.ts');
  const { INPUT_SIZE, encodeBoard } = await server.ssrLoadModule('/src/game/encoding.ts');
  const { chooseBotMove } = await server.ssrLoadModule('/src/game/bot.ts');
  const { search, chooseFromCounts, isVoluntaryLine3Loss } = await server.ssrLoadModule(
    '/src/game/selfplay.ts',
  );
  const { buildEloHistory, eloFromScore } = await server.ssrLoadModule('/src/train/elo.ts');
  const { buildCellStats, topLossCells, heatColor } = await server.ssrLoadModule(
    '/src/train/heatmap.ts',
  );
  const { buildMetricSteps, smoothMetric, smoothWindow } = await server.ssrLoadModule(
    '/src/train/metricSteps.ts',
  );
  const { barEdges } = await server.ssrLoadModule('/src/train/barLayout.ts');
  const {
    calibratePositions,
    calibrationError,
    calibrationPoints,
    calibrationTotal,
    emptyCalibration,
  } = await server.ssrLoadModule('/src/train/calibration.ts');
  const { buildTrainingReport } = await server.ssrLoadModule('/src/train/report.ts');
  const { buildAdvice } = await server.ssrLoadModule('/src/train/recommend.ts');

  assert.equal(INPUT_SIZE, 427, '7 planes of 61 cells');

  assert.equal(SYMMETRY_COUNT, 12, 'six rotations and six reflections');
  assert.equal(SYMMETRIES.length, 12);

  const unique = new Set();
  for (const permutation of SYMMETRIES) {
    assert.equal(permutation.length, BOARD_SIZE, 'a full permutation');
    assert.equal(new Set(permutation).size, BOARD_SIZE, 'a bijection');

    for (let cell = 0; cell < BOARD_SIZE; cell += 1) {
      const mapped = permutation[cell];
      assert.ok(mapped >= 0 && mapped < BOARD_SIZE, 'stays on the board');

      for (let direction = 0; direction < 6; direction += 1) {
        const neighbour = RAY[cell * 6 + direction];
        if (neighbour === -1) continue;

        let kept = false;
        for (let other = 0; other < 6; other += 1) {
          if (RAY[mapped * 6 + other] === permutation[neighbour]) kept = true;
        }
        assert.ok(kept, 'a symmetry keeps neighbours together');
      }
    }

    unique.add(Array.from(permutation).join(','));
  }
  assert.equal(unique.size, 12, 'the 12 permutations are distinct');
  assert.deepEqual(
    Array.from(SYMMETRIES[0]),
    CELLS.map((cell) => cell.index),
    'the first symmetry is the identity',
  );

  const current = new PolicyValueNet().exportWeights();
  assert.equal(current.length, 10);
  assert.equal(current[6].length, 48 * 128, '48-neuron value layer');

  // A checkpoint from the 32-neuron head: same trunk, smaller value tensors.
  const legacy = current.map((weights) => weights.slice());
  legacy[6] = current[6].slice(0, 32 * 128);
  legacy[7] = current[7].slice(0, 32);
  legacy[8] = current[8].slice(0, 32);

  const restored = new PolicyValueNet();
  assert.equal(restored.importWeights(legacy), true, 'legacy weights are accepted');
  assert.equal(restored.migratedFromLegacy, true, 'the migration is reported');

  const upgraded = restored.exportWeights();
  for (let index = 0; index < 6; index += 1) {
    assert.deepEqual(
      Array.from(upgraded[index]),
      Array.from(current[index]),
      'trunk and policy head are copied',
    );
  }
  assert.equal(upgraded[6].length, 48 * 128);
  assert.deepEqual(
    Array.from(upgraded[6].slice(0, 32 * 128)),
    Array.from(legacy[6]),
    'the learned value neurons are kept',
  );

  const empty = createBoard();
  const evaluation = restored.evaluate(encodeBoard(empty, 1, null));
  assert.ok(Number.isFinite(evaluation.value), 'the upgraded net still evaluates');

  const validation = restored.measureBatch([
    {
      x: encodeBoard(empty, 1, null),
      policy: new Float32Array(BOARD_SIZE).fill(1 / BOARD_SIZE),
      value: 0,
    },
  ]);
  assert.ok(Number.isFinite(validation.policyLoss), 'validation policy loss');
  assert.ok(Number.isFinite(validation.valueLoss) && validation.valueLoss >= 0);

  const strict = new PolicyValueNet();
  assert.equal(strict.importWeights(upgraded), true, 'current weights are accepted');
  assert.equal(strict.migratedFromLegacy, false, 'no migration on current weights');

  const optimizer = restored.exportOptimizer();
  assert.equal(optimizer.m.length, 10, 'one Adam moment per tensor');
  const optimizerCopy = new PolicyValueNet();
  assert.equal(optimizerCopy.importOptimizer(optimizer), true, 'Adam state is accepted');
  optimizer.stepCount = -1;
  assert.equal(optimizerCopy.importOptimizer(optimizer), false, 'bad Adam step rejected');

  const oldInputWeights = current.map((weights) => weights.slice());
  oldInputWeights[0] = new Float32Array(128 * 183);
  for (let index = 0; index < oldInputWeights[0].length; index += 1) {
    oldInputWeights[0][index] = (index % 17) / 17;
  }
  const migratedInput = new PolicyValueNet();
  assert.equal(
    migratedInput.importWeights(oldInputWeights),
    true,
    '3-plane weights are accepted',
  );
  assert.equal(migratedInput.migratedFromLegacy, true, 'the input migration is reported');
  const migratedInputWeights = migratedInput.exportWeights();
  assert.equal(migratedInputWeights[0].length, 128 * INPUT_SIZE);
  let inputCopied = true;
  for (let row = 0; row < 128; row += 1) {
    for (let index = 0; index < 183; index += 1) {
      if (
        migratedInputWeights[0][row * INPUT_SIZE + index] !==
        oldInputWeights[0][row * 183 + index]
      ) {
        inputCopied = false;
      }
    }
    for (let index = 183; index < INPUT_SIZE; index += 1) {
      if (migratedInputWeights[0][row * INPUT_SIZE + index] !== 0) inputCopied = false;
    }
  }
  assert.ok(inputCopied, 'the old input is copied and the new planes start at zero');

  const botBoard = createBoard();
  assert.equal(
    chooseBotMove(botBoard, 1),
    cellIndex(0, 0),
    'the bot opens at the centre',
  );

  // A gap fill wins with four without ever making a plain three.
  const winBoard = createBoard();
  for (const [q, r] of [
    [-2, 0],
    [-1, 0],
    [1, 0],
  ]) {
    winBoard[cellIndex(q, r)] = 1;
  }
  assert.equal(chooseBotMove(winBoard, 1), cellIndex(0, 0), 'the bot takes a win');

  const blockBoard = createBoard();
  for (const [q, r] of [
    [-2, 0],
    [-1, 0],
    [1, 0],
  ]) {
    blockBoard[cellIndex(q, r)] = 2;
  }
  assert.equal(chooseBotMove(blockBoard, 1), cellIndex(0, 0), 'the bot blocks a win');

  const avoidBoard = createBoard();
  avoidBoard[cellIndex(-1, 0)] = 1;
  avoidBoard[cellIndex(0, 0)] = 1;
  assert.notEqual(
    chooseBotMove(avoidBoard, 1),
    cellIndex(1, 0),
    'the bot refuses to make three in a row',
  );

  const ownWinBoard = createBoard();
  for (const [q, r] of [
    [-2, 0],
    [-1, 0],
    [1, 0],
  ]) {
    ownWinBoard[cellIndex(q, r)] = 1;
  }
  const ownWinInput = encodeBoard(ownWinBoard, 1, null);
  assert.equal(ownWinInput[3 * BOARD_SIZE + cellIndex(0, 0)], 1, 'own win plane');

  const ownLossBoard = createBoard();
  ownLossBoard[cellIndex(-1, 0)] = 1;
  ownLossBoard[cellIndex(0, 0)] = 1;
  const ownLossInput = encodeBoard(ownLossBoard, 1, null);
  assert.equal(ownLossInput[4 * BOARD_SIZE + cellIndex(1, 0)], 1, 'own loss plane');

  const oppWinBoard = createBoard();
  for (const [q, r] of [
    [-2, 0],
    [-1, 0],
    [1, 0],
  ]) {
    oppWinBoard[cellIndex(q, r)] = 2;
  }
  const oppWinInput = encodeBoard(oppWinBoard, 1, null);
  assert.equal(oppWinInput[5 * BOARD_SIZE + cellIndex(0, 0)], 1, 'opponent win plane');

  const oppLossBoard = createBoard();
  oppLossBoard[cellIndex(-1, 0)] = 2;
  oppLossBoard[cellIndex(0, 0)] = 2;
  const oppLossInput = encodeBoard(oppLossBoard, 1, null);
  assert.equal(oppLossInput[6 * BOARD_SIZE + cellIndex(1, 0)], 1, 'opponent loss plane');

  const symSample = {
    x: new Float32Array(INPUT_SIZE),
    policy: new Float32Array(BOARD_SIZE),
    value: 0,
    player: 1,
    game: 1,
  };
  for (let index = 0; index < INPUT_SIZE; index += 1) symSample.x[index] = index;
  const rotatedSample = symmetrySample(symSample, 1);
  const permutation = SYMMETRIES[1];
  let planesCopied = true;
  for (let cell = 0; cell < BOARD_SIZE; cell += 1) {
    const target = permutation[cell];
    for (let plane = 0; plane < 7; plane += 1) {
      if (rotatedSample.x[plane * BOARD_SIZE + target] !== symSample.x[plane * BOARD_SIZE + cell]) {
        planesCopied = false;
      }
    }
  }
  assert.ok(planesCopied, 'the symmetry copies all 7 planes');

  const solverNet = new PolicyValueNet();
  const solverWin = createBoard();
  for (const [q, r] of [
    [-2, 0],
    [-1, 0],
    [1, 0],
  ]) {
    solverWin[cellIndex(q, r)] = 1;
  }
  const winCounts = search(solverNet, solverWin, 1, null, 8, false).counts;
  assert.equal(
    chooseFromCounts(winCounts, solverWin, 0),
    cellIndex(0, 0),
    'the solver takes an immediate win',
  );

  const solverBlock = createBoard();
  for (const [q, r] of [
    [-2, 0],
    [-1, 0],
    [1, 0],
  ]) {
    solverBlock[cellIndex(q, r)] = 2;
  }
  const blockCounts = search(solverNet, solverBlock, 1, null, 8, false).counts;
  assert.equal(
    chooseFromCounts(blockCounts, solverBlock, 0),
    cellIndex(0, 0),
    'the solver blocks a single threat',
  );

  const solverSafe = createBoard();
  solverSafe[cellIndex(-1, 0)] = 1;
  solverSafe[cellIndex(0, 0)] = 1;
  const safeCounts = search(solverNet, solverSafe, 1, null, 8, false).counts;
  assert.equal(safeCounts[cellIndex(1, 0)], 0, 'the solver never visits a self-losing move');

  function boardFrom(stones) {
    const board = createBoard();
    for (const [q, r, player] of stones) board[cellIndex(q, r)] = player;
    return board;
  }

  const forcedLine3 = boardFrom([
    [0, -2, 1],
    [0, -1, 1],
    [0, 1, 1],
    [-1, 0, 2],
    [1, 0, 2],
    [0, 0, 2],
  ]);
  assert.equal(
    isVoluntaryLine3Loss(forcedLine3, cellIndex(0, 0), 1),
    false,
    'a block that makes three is forced when it stops a four',
  );

  const voluntaryLine3 = boardFrom([
    [0, -2, 1],
    [0, -1, 1],
    [-1, 0, 2],
    [1, 0, 2],
    [0, 0, 2],
  ]);
  assert.equal(
    isVoluntaryLine3Loss(voluntaryLine3, cellIndex(0, 0), 1),
    true,
    'a free line3 is voluntary',
  );

  const blockLine3 = boardFrom([
    [0, -2, 1],
    [0, -1, 1],
    [0, 1, 1],
    [1, 0, 2],
    [3, 0, 2],
    [2, 0, 2],
  ]);
  assert.equal(
    isVoluntaryLine3Loss(blockLine3, cellIndex(2, 0), 1),
    true,
    'blocking the four instead of making three is voluntary',
  );

  const blockMakesThree = boardFrom([
    [0, -2, 1],
    [0, -1, 1],
    [0, 1, 1],
    [-1, 0, 2],
    [1, 0, 2],
    [3, 0, 2],
    [2, 0, 2],
  ]);
  assert.equal(
    isVoluntaryLine3Loss(blockMakesThree, cellIndex(2, 0), 1),
    false,
    'a block that makes three is not a safe alternative',
  );

  const eloHistory = buildEloHistory(
    [
      { game: 1000, arenaScore: null },
      { game: 2000, arenaScore: 0.75 },
      { game: 3000, arenaScore: 0.5 },
    ],
    [2000],
    1000,
  );
  assert.equal(eloHistory.length, 2, 'the Elo history skips the reference creation');
  assert.equal(
    eloHistory[0].elo,
    eloFromScore(0.75, 1000),
    'the first Elo uses the initial reference',
  );
  assert.equal(
    eloHistory[1].reference,
    eloHistory[0].elo,
    'a promotion moves the reference',
  );
  assert.equal(
    eloHistory[1].elo,
    eloFromScore(0.5, eloHistory[0].elo),
    'the next Elo uses the promoted reference',
  );

  const samplePoint = {
    game: 100,
    policyLoss: 1.5,
    valueLoss: 0.4,
    valPolicyLoss: 1.6,
    valValueLoss: 0.45,
    validationGame: 1000,
    avgLength: 9,
    evalWinRate: 0.7,
    arenaScore: 0.55,
    arenaGamesPlayed: 20,
  };
  const cellStats = buildCellStats([1000, 0, 500], [10, 0, 50]);
  assert.equal(cellStats.length, 61, 'one entry per cell');
  assert.equal(cellStats[0].rate, 0.01, 'the loss rate divides by the moves played');
  assert.equal(cellStats[1].rate, null, 'a cell never played has no rate');
  assert.equal(cellStats[2].rate, 0.1, 'a cell that loses more often has a higher rate');
  assert.equal(topLossCells(cellStats, 5, 1)[0].cell, 2, 'the worst cell comes first');
  assert.equal(topLossCells(cellStats, 5, 1001).length, 0, 'rare cells are left out');
  assert.equal(heatColor(0, 'rate'), 'rgb(242 244 248)', 'the low end is pale');
  assert.equal(heatColor(1, 'rate'), 'rgb(192 57 43)', 'the high end is strong');
  assert.equal(heatColor(2, 'rate'), 'rgb(192 57 43)', 'values above one are clamped');
  assert.equal(heatColor(-1, 'frequency'), 'rgb(242 244 248)', 'values below zero are clamped');

  const line3Steps = buildMetricSteps([
    { ...samplePoint, game: 1, line3Loss: 1, line3Voluntary: 1 },
    { ...samplePoint, game: 2, line3Loss: 0, line3Voluntary: 0 },
  ]);
  assert.equal(line3Steps[0].line3Rate, 0.5, 'the step averages the line3 flag');
  assert.equal(line3Steps[0].line3VoluntaryRate, 0.5, 'the step averages the voluntary flag');

  assert.deepEqual(
    barEdges([0, 30, 60, 100]),
    [
      [0, 15],
      [15, 45],
      [45, 80],
      [80, 100],
    ],
    'the bars share their edges',
  );
  assert.deepEqual(barEdges([50]), [[49.1, 50.9]], 'a single bar has a small width');
  assert.deepEqual(barEdges([]), [], 'no bars without points');

  const calibration = calibratePositions([0.9, 0.7, -0.9, 0.1], [1, 0, -1, 0]);
  assert.equal(calibration.length, 5, 'five calibration buckets');
  assert.equal(calibrationTotal(calibration), 4, 'every position lands in a bucket');
  assert.equal(calibration[4].count, 2, 'two high predictions');
  assert.equal(calibration[0].count, 1, 'one low prediction');
  const calibrationGap = calibrationError(calibration);
  assert.ok(calibrationGap > 0 && calibrationGap < 0.6, 'the gap stays in the unit range');
  assert.equal(calibrationError(emptyCalibration()), null, 'no positions, no gap');
  assert.equal(calibrationPoints(calibration)[0].index, 0, 'points keep the bucket order');

  const trendSteps = buildMetricSteps([
    { ...samplePoint, game: 1, result: 1, firstPlayerResult: 1, policyEntropy: 2 },
    { ...samplePoint, game: 2, result: 2, firstPlayerResult: -1, policyEntropy: 4 },
  ]);
  assert.equal(trendSteps[0].blackRate, 0.5, 'the step counts the black wins');
  assert.equal(trendSteps[0].blueRate, 0.5, 'the step counts the blue wins');
  assert.equal(trendSteps[0].vndDrawRate, 0, 'the step counts the draws');
  assert.equal(trendSteps[0].firstRate, 0.5, 'the step counts the first-player wins');
  assert.equal(trendSteps[0].secondRate, 0.5, 'the step counts the second-player wins');
  assert.equal(trendSteps[0].policyEntropy, 3, 'the step averages the entropy');

  const smoothSteps = Array.from({ length: 10 }, (_, index) => ({
    ...samplePoint,
    game: (index + 1) * 100,
    firstRate: index % 2 === 0 ? 0 : 1,
  }));
  assert.equal(smoothWindow(10), 5, 'a short run keeps five steps in the window');
  assert.equal(smoothWindow(1000), 50, 'the window follows 5 % of the run');
  const smoothPoints = smoothMetric(smoothSteps, (step) => step.firstRate);
  assert.equal(smoothPoints.length, 10, 'the smoothed curve keeps every step');
  assert.equal(smoothPoints[4].y, 0.4, 'the first full window averages the percentages');
  assert.equal(smoothPoints[9].y, 0.6, 'the window slides to the last step');
  assert.equal(
    smoothMetric([{ game: 100, firstRate: null }], (step) => step.firstRate).length,
    0,
    'a step without a value adds no point',
  );

  const stopAdvice = buildAdvice({
    games: 20000,
    botRate: 0.995,
    loss: 1.9,
    lossBefore: 1.92,
    elo: 1100,
    eloBefore: 1090,
  });
  assert.equal(stopAdvice.kind, 'stop', 'flat signals stop the training');
  assert.equal(stopAdvice.signals.length, 3, 'the advice shows three signals');
  assert.equal(
    buildAdvice({
      games: 20000,
      botRate: 0.8,
      loss: 1.9,
      lossBefore: 1.92,
      elo: 1100,
      eloBefore: 1090,
    }).kind,
    'continue',
    'a weak fixed bot keeps the training going',
  );
  assert.equal(
    buildAdvice({
      games: 20000,
      botRate: 0.995,
      loss: 1.9,
      lossBefore: 1.92,
      elo: 1200,
      eloBefore: 1090,
    }).kind,
    'continue',
    'a rising Elo keeps the training going',
  );
  assert.equal(
    buildAdvice({
      games: 500,
      botRate: null,
      loss: null,
      lossBefore: null,
      elo: null,
      eloBefore: null,
    }).kind,
    'wait',
    'a young run waits',
  );

  const report = buildTrainingReport({
    metrics: {
      games: 100,
      positions: 2048,
      steps: 400,
      policyLoss: 1.5,
      valueLoss: 0.4,
      totalLoss: 1.9,
      evalWinRate: 0.7,
      arenaScore: 0.55,
      arenaGamesPlayed: 20,
      arenaScoreReferenceGame: 100,
      referenceGame: 100,
      arenaPromotions: [100],
      avgLength: 9,
      blackWins: 50,
      blueWins: 50,
      draws: 0,
      firstPlayerGames: 100,
      firstPlayerWins: 52,
      validationGame: 1000,
      arenaElo: 1063,
      referenceElo: 1000,
      line3Losses: 12,
      line3VoluntaryLosses: 2,
      line3VoluntaryGames: 100,
      line3Games: 100,
      line3RecentLosses: 12,
      line3VoluntaryRecentLosses: 2,
      line3RecentGames: 100,
      cellMoves: [1000, 0, 500],
      cellLosses: [10, 0, 50],
      valueBins: calibration,
      resumeWarning: null,
      lastResult: 'Noir gagne en 9 coups.',
      lastResultWinner: 1,
    },
    points: [samplePoint],
    recent: [],
    speed: 'fast',
    status: 'running',
    checkpoint: null,
  });

  assert.ok(report.includes('validation politique'), 'the report shows the validation loss');
  assert.ok(report.includes('perte_politique_validation'), 'the step table has validation');
  assert.ok(report.includes('score_evaluation'), 'the step table has the new score name');
  assert.ok(report.includes('bot fixe'), 'the report names the evaluation bot');
  assert.ok(report.includes('pertes par coup de 3'), 'the report shows the line3 rate');
  assert.ok(report.includes('12.0 %'), 'the line3 rate is formatted');
  assert.ok(report.includes('premier joueur'), 'the report shows first-player wins');
  assert.ok(report.includes('niveau estimé (Elo)'), 'the report shows the Elo estimate');
  assert.ok(report.includes('parties séparées'), 'the report shows the validation split');
  assert.ok(report.includes('volontaires'), 'the report separates voluntary line3 losses');
  assert.ok(report.includes('jeu_validation'), 'the step table names the validation set');
  assert.ok(report.includes('CASES — TAUX DE PERTE'), 'the report has the cell heatmap data');
  assert.ok(report.includes('3;500;50;0.1000'), 'the worst cell is listed');
  assert.ok(report.includes('taux_line3'), 'the step table has the line3 rate');
  assert.ok(report.includes('taux_noir'), 'the step table has the colour rates');
  assert.ok(report.includes('entropie politique'), 'the report shows the policy entropy');
  assert.ok(report.includes('CALIBRATION DE LA VALEUR'), 'the report has the calibration rows');

  const logIndex = report.indexOf('LOGS — HISTORIQUE PAR PARTIE');
  assert.ok(logIndex > 0, 'the raw log is present');
  assert.ok(!report.slice(logIndex).includes('RÉSULTATS'), 'nothing follows the raw log');
  const reportLines = report.split('\n');
  assert.equal(
    reportLines[reportLines.length - 1],
    '100;1.5000;0.4000;9.00;0.700;0.550;20',
    'the report ends on the last game log row',
  );

  const longRun = Array.from({ length: 1000 }, (_, index) => ({
    ...samplePoint,
    game: index + 1,
    evalWinRate: (index + 1) % 200 === 0 ? 0.7 : null,
    arenaScore: (index + 1) % 100 === 0 ? 0.55 : null,
    arenaGamesPlayed: (index + 1) % 100 === 0 ? 20 : null,
  }));
  const longReport = buildTrainingReport({
    metrics: {
      games: 1000,
      positions: 9000,
      steps: 4000,
      policyLoss: 1.5,
      valueLoss: 0.4,
      totalLoss: 1.9,
      evalWinRate: 0.7,
      arenaScore: 0.55,
      arenaGamesPlayed: 20,
      arenaScoreReferenceGame: 1000,
      referenceGame: 1000,
      arenaPromotions: [1000],
      avgLength: 9,
      blackWins: 500,
      blueWins: 500,
      draws: 0,
      firstPlayerGames: 1000,
      firstPlayerWins: 510,
      validationGame: 1000,
      arenaElo: 1063,
      referenceElo: 1000,
      line3Losses: 120,
      line3VoluntaryLosses: 20,
      line3VoluntaryGames: 1000,
      line3Games: 1000,
      line3RecentLosses: 12,
      line3VoluntaryRecentLosses: 2,
      line3RecentGames: 100,
      resumeWarning: null,
      lastResult: 'Noir gagne en 9 coups.',
      lastResultWinner: 1,
    },
    points: longRun,
    recent: [],
    speed: 'fast',
    status: 'running',
    checkpoint: null,
  });
  const longLog = longReport.slice(longReport.indexOf('LOGS — HISTORIQUE PAR PARTIE'));
  const longRows = longLog.split('\n').filter((line) => /^\d+;/.test(line));
  assert.ok(longRows.length < 200, 'the raw log is sampled');
  assert.ok(longRows.length > 100, 'the recent games are kept');
  assert.ok(longRows[longRows.length - 1].startsWith('1000;'), 'the last game is kept');

  console.log('Training checks passed.');
} finally {
  await server.close();
}
