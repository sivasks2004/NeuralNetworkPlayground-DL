// App.jsx
import React, { useState, useEffect } from "react";
import Controls from "./components/controls";
import PerceptronCanvas from "./components/PerceptronCanvas";
import { trainNetwork, forward } from "./PerceptronSimulator";
import "bootstrap/dist/css/bootstrap.min.css";

// Default small dataset (AND)
const DEFAULT_DATASET = [
  { x: [0, 0], y: 0 },
  { x: [0, 1], y: 0 },
  { x: [1, 0], y: 0 },
  { x: [1, 1], y: 1 },
];

// === Initialize empty weights and biases ===
function initEmptyWeights(inputCount = 2, hiddenCount = 4) {
  return {
    inputToHidden: Array.from({ length: hiddenCount }, () =>
      Array(inputCount).fill("")
    ),
    hiddenBias: Array(hiddenCount).fill(""),
    hiddenToOutput: Array(hiddenCount).fill(""),
    outputBias: "",
  };
}

// === Activation functions ===
function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}
function step(x) {
  return x >= 0 ? 1 : 0;
}
function tanhFunc(x) {
  return Math.tanh(x);
}
function relu(x) {
  return Math.max(0, x);
}
function leakyRelu(x) {
  return x >= 0 ? x : 0.01 * x;
}
function linear(x) {
  return x;
}

// === Derivatives for backprop ===
function derivative(name, x) {
  switch (name) {
    case "Sigmoid":
      return sigmoid(x) * (1 - sigmoid(x));
    case "Tanh":
      return 1 - Math.pow(Math.tanh(x), 2);
    case "ReLU":
      return x > 0 ? 1 : 0;
    case "LeakyReLU":
      return x > 0 ? 1 : 0.01;
    case "Linear":
      return 1;
    case "Step":
      return 0;
    default:
      return sigmoid(x) * (1 - sigmoid(x));
  }
}

function getActivationFunc(name) {
  switch (name) {
    case "Sigmoid":
      return sigmoid;
    case "Step":
      return step;
    case "Tanh":
      return tanhFunc;
    case "ReLU":
      return relu;
    case "LeakyReLU":
      return leakyRelu;
    case "Linear":
      return linear;
    default:
      return sigmoid;
  }
}

// === Validate weights before training ===
function validateWeightsDetailed(weights) {
  for (let j = 0; j < weights.inputToHidden.length; j++) {
    for (let i = 0; i < weights.inputToHidden[j].length; i++) {
      const v = weights.inputToHidden[j][i];
      if (v === "" || v === null || isNaN(v))
        return `Input → Hidden weight H${j + 1} → I${i + 1} is missing`;
    }
  }
  for (let j = 0; j < weights.hiddenBias.length; j++) {
    const v = weights.hiddenBias[j];
    if (v === "" || v === null || isNaN(v))
      return `Hidden Bias bH${j + 1} is missing`;
  }
  for (let j = 0; j < weights.hiddenToOutput.length; j++) {
    const v = weights.hiddenToOutput[j];
    if (v === "" || v === null || isNaN(v))
      return `Hidden → Output weight H${j + 1} → O is missing`;
  }
  if (
    weights.outputBias === "" ||
    weights.outputBias === null ||
    isNaN(weights.outputBias)
  )
    return "Output Bias bO is missing";

  return true;
}

// ======================= Weights Editor ==========================
function WeightsEditor({ weights, setWeights, setDisplayWeights }) {
  const handleChange = (path, index, subIndex, value) => {
    const newWeights = JSON.parse(JSON.stringify(weights));
    const parsed = parseFloat(value);
    if (path === "inputToHidden")
      newWeights.inputToHidden[index][subIndex] = isNaN(parsed) ? "" : parsed;
    else if (path === "hiddenBias")
      newWeights.hiddenBias[index] = isNaN(parsed) ? "" : parsed;
    else if (path === "hiddenToOutput")
      newWeights.hiddenToOutput[index] = isNaN(parsed) ? "" : parsed;
    else if (path === "outputBias")
      newWeights.outputBias = isNaN(parsed) ? "" : parsed;
    setWeights(newWeights);
    setDisplayWeights(newWeights);
  };

  return (
    <div>
      <h5 className="mb-3">Edit Weights</h5>
      <div className="d-flex flex-wrap gap-4">
        {/* Input → Hidden */}
        <div>
          <strong>Input → Hidden</strong>
          {weights.inputToHidden.map((row, j) => (
            <div key={j} className="mb-2">
              H{j + 1}{" "}
              {row.map((v, i) => (
                <input
                  key={i}
                  type="number"
                  step="0.1"
                  value={v}
                  onChange={(e) =>
                    handleChange("inputToHidden", j, i, e.target.value)
                  }
                  className={`form-control d-inline-block me-2 ${v === "" ? "border-danger" : ""
                    }`}
                  style={{ width: 80 }}
                />
              ))}
            </div>
          ))}
        </div>

        {/* Hidden Bias */}
        <div>
          <strong>Hidden Bias</strong>
          {weights.hiddenBias.map((v, j) => (
            <div key={j} className="mb-2">
              b<sub>H{j + 1}</sub>{" "}
              <input
                type="number"
                step="0.1"
                value={v}
                onChange={(e) =>
                  handleChange("hiddenBias", j, null, e.target.value)
                }
                className={`form-control d-inline-block me-2 ${v === "" ? "border-danger" : ""
                  }`}
                style={{ width: 70 }}
              />
            </div>
          ))}
        </div>

        {/* Hidden → Output */}
        <div>
          <strong>Hidden → Output</strong>
          {weights.hiddenToOutput.map((v, j) => (
            <div key={j} className="mb-2">
              H{j + 1} → O{" "}
              <input
                type="number"
                step="0.1"
                value={v}
                onChange={(e) =>
                  handleChange("hiddenToOutput", j, null, e.target.value)
                }
                className={`form-control d-inline-block me-2 ${v === "" ? "border-danger" : ""
                  }`}
                style={{ width: 80 }}
              />
            </div>
          ))}
        </div>

        {/* Output Bias */}
        <div>
          <strong>Output Bias</strong>
          <div className="mt-2 d-flex align-items-center">
            <label className="me-2 mb-0">
              b<sub>O</sub>
            </label>
            <input
              type="number"
              step="0.1"
              value={weights.outputBias}
              onChange={(e) =>
                handleChange("outputBias", null, null, e.target.value)
              }
              className={`form-control ${weights.outputBias === "" ? "border-danger" : ""
                }`}
              style={{ width: 80 }}
            />
          </div>
        </div>
      </div>
    </div>
  );
}

// ========================= Main App =============================
export default function App() {
  const [config, setConfig] = useState({
    activation: "Sigmoid",
    lr: 0.3,
    epochs: 15,
  });
  const [weights, setWeights] = useState(() => initEmptyWeights(2, 4));
  const [displayWeights, setDisplayWeights] = useState(weights);
  const [history, setHistory] = useState([]);
  const [finalOutput, setFinalOutput] = useState(null); // single output for selected input
  const [epoch, setEpoch] = useState(0);
  const [training, setTraining] = useState(false);
  const [loss, setLoss] = useState(null);

  // Selected input combination (dropdown)
  const [selectedInput, setSelectedInput] = useState([0, 0]);

  // Helper: compute mean squared error
  const computeLoss = (dataset, weights, actFunc) => {
    let total = 0;
    for (const sample of dataset) {
      const f = forward(sample.x, weights, actFunc);
      total += Math.pow(sample.y - f.outA, 2);
    }
    return total / dataset.length;
  };

  // Train step-by-step with live updates
  
  const onTrain = () => {
    const validation = validateWeightsDetailed(weights);
    if (validation !== true) {
      alert(`Cannot train! ${validation}`);
      return;
    }

    const wClone = JSON.parse(JSON.stringify(weights));
    const actFunc = getActivationFunc(config.activation);

    if (config.activation !== "Sigmoid") {
      alert("Live training is only implemented for Sigmoid in this demo.");
      return;
    }

    setHistory([wClone]);
    setEpoch(0);
    setTraining(true);
    setLoss(null);

    let currentWeights = JSON.parse(JSON.stringify(wClone));
    let epochCount = 0;

    const timer = setInterval(() => {
      if (epochCount >= config.epochs) {
        clearInterval(timer);
        setTraining(false);
        return;
      }

      // one epoch of training
      const hist = trainNetwork(
        currentWeights,
        DEFAULT_DATASET,
        1, // train only 1 epoch at a time
        config.lr,
        sigmoid,
        (x) => derivative("Sigmoid", x)
      );

      currentWeights = hist[hist.length - 1];
      epochCount++;

      // Update states
      setHistory((prev) => [...prev, currentWeights]);
      setWeights(JSON.parse(JSON.stringify(currentWeights)));
      setDisplayWeights(currentWeights);
      setEpoch(epochCount);

      // Compute output only for selected input
      try {
        const f = forward(selectedInput, currentWeights, actFunc);
        setFinalOutput(Number(f.outA.toFixed(3)));
      } catch (err) {
        setFinalOutput(null);
      }

      // Compute loss live
      const currentLoss = computeLoss(DEFAULT_DATASET, currentWeights, actFunc);
      setLoss(Number(currentLoss.toFixed(4)));
    }, 500); // 500ms delay for live update
  };

  function onResetWeights() {
    const w = initEmptyWeights(2, 4);
    setWeights(w);
    setDisplayWeights(w);
    setHistory([]);
    setFinalOutput(null);
    setEpoch(0);
    setTraining(false);
    setLoss(null);
  }

  // Recompute single output when displayWeights or selectedInput change (when not training)
  // Recompute single output only if training has started or after at least 1 history step
useEffect(() => {
  const actFunc = getActivationFunc(config.activation);

  // Only compute output if history exists
  if (!training && history.length > 0) {
    const valid = validateWeightsDetailed(displayWeights) === true;
    if (valid) {
      try {
        const f = forward(selectedInput, displayWeights, actFunc);
        setFinalOutput(Number(f.outA.toFixed(3)));
        const currentLoss = computeLoss(DEFAULT_DATASET, displayWeights, actFunc);
        setLoss(Number(currentLoss.toFixed(4)));
      } catch (err) {
        setFinalOutput(null);
      }
    } else {
      setFinalOutput(null);
      setLoss(null);
    }
  } else if (!training && history.length === 0) {
    // If no training has occurred, hide output
    setFinalOutput(null);
    setLoss(null);
  }
  // eslint-disable-next-line react-hooks/exhaustive-deps
}, [displayWeights, selectedInput, config.activation, training, history]);

  // Add these inside the App component, before the return statement

  const onPlay = () => {
    if (!training) {
      onTrain(); // Start training if not already started
    }
  };

  const onPause = () => {
    // Pausing live training: simply stop the interval
    // We'll need a ref to store the interval ID
    if (training) {
      setTraining(false);
    }
  };

  const onStep = () => {
    // Perform one epoch step manually
    if (!training) {
      const validation = validateWeightsDetailed(weights);
      if (validation !== true) {
        alert(`Cannot step! ${validation}`);
        return;
      }

      const actFunc = getActivationFunc(config.activation);
      const wClone = JSON.parse(JSON.stringify(weights));

      // Train only 1 epoch
      const hist = trainNetwork(
        wClone,
        DEFAULT_DATASET,
        1,
        config.lr,
        sigmoid,
        (x) => derivative("Sigmoid", x)
      );
      const newWeights = hist[hist.length - 1];

      setWeights(JSON.parse(JSON.stringify(newWeights)));
      setDisplayWeights(newWeights);
      setHistory((prev) => [...prev, newWeights]);
      setEpoch((prev) => prev + 1);

      // Compute output for selected input
      try {
        const f = forward(selectedInput, newWeights, actFunc);
        setFinalOutput(Number(f.outA.toFixed(3)));
      } catch (err) {
        setFinalOutput(null);
      }

      // Compute loss
      const currentLoss = computeLoss(DEFAULT_DATASET, newWeights, actFunc);
      setLoss(Number(currentLoss.toFixed(4)));
    }
  };

  return (
    <div className="container py-3">
      {/* Header */}
      <header className="text-center mb-4">
        <h1 className="mb-1">Neural Network Playground</h1>
        <p className="text-muted">Interactive visualization of neural networks</p>
      </header>

      {/* Controls + Weights Editor */}
      <div className="row mb-4">
        <div className="col-md-5 bg-light p-3 rounded shadow-sm">
          <Controls
            config={config}
            setConfig={setConfig}
            onTrain={onTrain}
            onPlay={onPlay}
            onPause={onPause}
            onStep={onStep}
            onResetWeights={onResetWeights}
            animPlaying={training}
          />

          {/* Note + Dropdown placed below the note, inside Controls column */}
          <div className="mt-3">
            <small className="text-muted d-block mb-2">
              Note: select which input combination to test the network with.
            </small>
            <label className="form-label fw-bold">Select Input Combination</label>
            <select
              className="form-select"
              value={selectedInput.join(",")}
              onChange={(e) => setSelectedInput(e.target.value.split(",").map(Number))}
            >
              <option value="0,0">[0,0]</option>
              <option value="0,1">[0,1]</option>
              <option value="1,0">[1,0]</option>
              <option value="1,1">[1,1]</option>
            </select>
          </div>
        </div>

        <div className="col-md-7 bg-light p-3 rounded shadow-sm">
          <WeightsEditor
            weights={weights}
            setWeights={setWeights}
            setDisplayWeights={setDisplayWeights}
          />
        </div>
      </div>

      {/* Neural Network + Outputs */}
      <div className="row mb-4">
        <div className="col-md-7 bg-white p-3 rounded shadow-sm">
          <PerceptronCanvas
            inputs={selectedInput}
            weights={displayWeights}
            width={820}
            height={420}
            activation={getActivationFunc(config.activation)}
          />
        </div>
        <div className="col-md-5 bg-white p-3 rounded shadow-sm">
          <h5>Output</h5>
          {finalOutput === null ? (
            <p className="text-muted">Press Train to see output</p>
          ) : (
            <div>
              [{selectedInput.join(", ")}] → {finalOutput}
            </div>
          )}
          <div className="mt-3">
            <strong>Epoch Progress:</strong> {epoch}/{config.epochs}
            {training && <span className="text-success ms-2">(Training...)</span>}
          </div>
          <div className="mt-2">
            <strong>Loss:</strong>{" "}
            {loss !== null ? loss : <span className="text-muted">Not computed yet</span>}
          </div>
        </div>
      </div>
    </div>
  );
}
