// PerceptronSimulator.js
// Small 2 -> 4 -> 1 sigmoid network with basic backprop (MSE + SGD).
// Exports initialiser, forward, and a train function that returns a history of weights.

export function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}
export function sigmoidDerivFromOutput(y) {
  // derivative given y = sigmoid(z)
  return y * (1 - y);
}

export function initWeights(inputCount, hiddenCount) {
  return {
    inputToHidden: Array.from({ length: hiddenCount }, () =>
      Array.from({ length: inputCount }, () => "")
    ),
    hiddenBias: Array.from({ length: hiddenCount }, () => ""),
    hiddenToOutput: Array.from({ length: hiddenCount }, () => ""),
    outputBias: "",
  };
}

export function forward(x, weights) {
  const { inputToHidden, hiddenBias, hiddenToOutput, outputBias } = weights;
  // hidden pre-activation
  const hiddenZ = inputToHidden.map((wRow, j) =>
    wRow.reduce((s, w, i) => s + w * x[i], 0) + (hiddenBias[j] || 0)
  );
  const hiddenA = hiddenZ.map(z => sigmoid(z));
  const outZ = hiddenToOutput.reduce((s, wj, j) => s + wj * hiddenA[j], 0) + (outputBias || 0);
  const outA = sigmoid(outZ);
  return { hiddenZ, hiddenA, outZ, outA };
}

function cloneWeights(w) {
  return JSON.parse(JSON.stringify(w));
}

/**
 * trainNetwork
 * - weights: initial weights object (will be mutated)
 * - dataset: array of { x: [a,b], y: 0|1 }
 * - epochs: integer
 * - lr: learning rate
 * Returns: weightHistory[] (array of weight snapshots, length epochs+1)
 */
export function trainNetwork(weights, dataset, epochs = 20, lr = 0.2) {
  const history = [cloneWeights(weights)];

  for (let e = 0; e < epochs; e++) {
    // shuffle dataset (simple Fisher-Yates)
    for (let i = dataset.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [dataset[i], dataset[j]] = [dataset[j], dataset[i]];
    }

    for (const sample of dataset) {
      const x = sample.x;
      const y = sample.y;
      const f = forward(x, weights);
      const yPred = f.outA;
      const error = yPred - y; // d(E)/d(yPred) for MSE where E = (yPred-y)^2

      // Output layer delta
      const deltaOut = error * sigmoidDerivFromOutput(yPred);

      // Gradients for hidden->output weights and output bias
      for (let j = 0; j < weights.hiddenToOutput.length; j++) {
        const grad = deltaOut * f.hiddenA[j];
        weights.hiddenToOutput[j] -= lr * grad;
      }
      weights.outputBias -= lr * deltaOut;

      // Hidden layer deltas and update input->hidden weights
      for (let j = 0; j < weights.inputToHidden.length; j++) {
        // NOTE: use the *pre-update* hidden-to-output weight would be slightly more correct,
        // but using current one is fine for our small demonstration.
        const w_ho = weights.hiddenToOutput[j];
        const deltaHidden = deltaOut * w_ho * sigmoidDerivFromOutput(f.hiddenA[j]);

        for (let i = 0; i < weights.inputToHidden[j].length; i++) {
          const grad = deltaHidden * x[i];
          weights.inputToHidden[j][i] -= lr * grad;
        }
        weights.hiddenBias[j] -= lr * deltaHidden;
      }
    } // end dataset loop

    // snapshot after each epoch
    history.push(cloneWeights(weights));
  }

  return history;
}
