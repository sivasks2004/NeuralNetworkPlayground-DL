// App.jsx
import React, { useState, useRef, useEffect } from "react";
import Controls from "./components/controls";
import PerceptronCanvas from "./components/PerceptronCanvas";
import { trainNetwork, forward } from "./PerceptronSimulator";
import "bootstrap/dist/css/bootstrap.min.css"; // Bootstrap import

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
    inputToHidden: Array.from({ length: hiddenCount }, () => Array(inputCount).fill("")),
    hiddenBias: Array(hiddenCount).fill(""),
    hiddenToOutput: Array(hiddenCount).fill(""),
    outputBias: ""
  };
}

// === Activation functions ===
function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
function step(x) { return x >= 0 ? 1 : 0; }
function tanhFunc(x) { return Math.tanh(x); }
function relu(x) { return Math.max(0, x); }
function leakyRelu(x) { return x >= 0 ? x : 0.01 * x; }
function linear(x) { return x; }

// === Derivatives for backprop ===
function derivative(name, x) {
  switch (name) {
    case "Sigmoid": return sigmoid(x) * (1 - sigmoid(x));
    case "Tanh": return 1 - Math.pow(Math.tanh(x), 2);
    case "ReLU": return x > 0 ? 1 : 0;
    case "LeakyReLU": return x > 0 ? 1 : 0.01;
    case "Linear": return 1;
    case "Step": return 0;
    default: return sigmoid(x) * (1 - sigmoid(x));
  }
}

function getActivationFunc(name) {
  switch (name) {
    case "Sigmoid": return sigmoid;
    case "Step": return step;
    case "Tanh": return tanhFunc;
    case "ReLU": return relu;
    case "LeakyReLU": return leakyRelu;
    case "Linear": return linear;
    default: return sigmoid;
  }
}

// === Validate weights before training ===
function validateWeights(weights) {
  for (let row of weights.inputToHidden)
    for (let v of row) if (v === "" || v === null || isNaN(v)) return false;

  for (let v of weights.hiddenBias) if (v === "" || v === null || isNaN(v)) return false;
  for (let v of weights.hiddenToOutput) if (v === "" || v === null || isNaN(v)) return false;
  if (weights.outputBias === "" || weights.outputBias === null || isNaN(weights.outputBias)) return false;

  return true;
}

// ======================= Weights Editor ==========================
function WeightsEditor({ weights, setWeights, setDisplayWeights }) {
  const handleChange = (path, index, subIndex, value) => {
    const newWeights = JSON.parse(JSON.stringify(weights));
    const parsed = parseFloat(value);
    if (path === "inputToHidden") newWeights.inputToHidden[index][subIndex] = isNaN(parsed) ? "" : parsed;
    else if (path === "hiddenBias") newWeights.hiddenBias[index] = isNaN(parsed) ? "" : parsed;
    else if (path === "hiddenToOutput") newWeights.hiddenToOutput[index] = isNaN(parsed) ? "" : parsed;
    else if (path === "outputBias") newWeights.outputBias = isNaN(parsed) ? "" : parsed;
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
                  onChange={(e) => handleChange("inputToHidden", j, i, e.target.value)}
                  className={`form-control d-inline-block me-2 ${v === "" ? "border-danger" : ""}`}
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
                onChange={(e) => handleChange("hiddenBias", j, null, e.target.value)}
                className={`form-control d-inline-block me-2 ${v === "" ? "border-danger" : ""}`}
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
                onChange={(e) => handleChange("hiddenToOutput", j, null, e.target.value)}
                className={`form-control d-inline-block me-2 ${v === "" ? "border-danger" : ""}`}
                style={{ width: 80 }}
              />
            </div>
          ))}
        </div>

        {/* Output Bias */}
        <div>
          <strong>Output Bias</strong>
          <div className="mt-2 d-flex align-items-center">
            <label className="me-2 mb-0">b<sub>O</sub></label>
            <input
              type="number"
              step="0.1"
              value={weights.outputBias}
              onChange={(e) => handleChange("outputBias", null, null, e.target.value)}
              className={`form-control ${weights.outputBias === "" ? "border-danger" : ""}`}
              style={{ width: 80 }}
            />
          </div>
        </div>
      </div>
    </div>
  );
}

// ========================= Helper Functions ==========================
function interpolateWeights(w1, w2, t) {
  const out = {
    inputToHidden: [],
    hiddenBias: [],
    hiddenToOutput: [],
    outputBias: (1 - t) * w1.outputBias + t * w2.outputBias,
  };
  for (let j = 0; j < w1.inputToHidden.length; j++) {
    out.inputToHidden[j] = w1.inputToHidden[j].map(
      (v, i) => (1 - t) * v + t * w2.inputToHidden[j][i]
    );
  }
  out.hiddenBias = w1.hiddenBias.map((v, i) => (1 - t) * v + t * w2.hiddenBias[i]);
  out.hiddenToOutput = w1.hiddenToOutput.map((v, i) => (1 - t) * v + t * w2.hiddenToOutput[i]);
  return out;
}

// ========================= Main App =============================
export default function App() {
  const [config, setConfig] = useState({ activation: "Sigmoid", lr: 0.3, epochs: 15 });
  const [weights, setWeights] = useState(() => initEmptyWeights(2, 4)); // start empty
  const [displayWeights, setDisplayWeights] = useState(weights);
  const [dataset, setDataset] = useState(DEFAULT_DATASET);
  const [history, setHistory] = useState([]);
  const animRef = useRef(null);
  const [animPlaying, setAnimPlaying] = useState(false);
  const [currentStep, setCurrentStep] = useState(0);


  // --- Validate weights and give detailed feedback ---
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

    if (weights.outputBias === "" || weights.outputBias === null || isNaN(weights.outputBias))
      return "Output Bias bO is missing";

    return true; // all good
  }

  // onTrain function ---
  const onTrain = () => {
    const validation = validateWeightsDetailed(weights);
    if (validation !== true) {
      alert(`Cannot train! ${validation}`);
      return;
    }

    const wClone = JSON.parse(JSON.stringify(weights));
    const actFunc = getActivationFunc(config.activation);
    let hist = [];

    if (config.activation === "Sigmoid") {
      hist = trainNetwork(
        wClone,
        JSON.parse(JSON.stringify(dataset)),
        config.epochs,
        config.lr,
        sigmoid,
        (x) => derivative("Sigmoid", x)
      );
    } else {
      // For non-Sigmoid, just show initial weights as history
      hist = [wClone];
    }

    setHistory(hist);
    setCurrentStep(0);
    setDisplayWeights(hist[0] || weights);
    playAnimation(hist);
  };

  // --- Animation ---
  function playAnimation(hist = history) {
    if (!hist || hist.length < 2) { setAnimPlaying(false); return; }
    setAnimPlaying(true);
    let idx = 0;
    const stepDuration = 600, frames = 18;
    const frameMs = Math.round(stepDuration / frames);

    function playNext() {
      if (idx >= hist.length - 1) { setAnimPlaying(false); return; }
      const start = hist[idx], end = hist[idx + 1]; let f = 0;
      animRef.current = setInterval(() => {
        f++;
        const t = Math.min(1, f / frames);
        const interp = interpolateWeights(start, end, t);
        setDisplayWeights(interp);
        if (t >= 1) {
          clearInterval(animRef.current);
          idx++;
          setCurrentStep(idx);
          setTimeout(playNext, 80);
        }
      }, frameMs);
    }
    playNext();
  }

  function onPlay() { if (history.length < 2) { alert("No training history. Press Train first."); return; } if (!animPlaying) playAnimation(); }
  function onPause() { if (animRef.current) { clearInterval(animRef.current); animRef.current = null; } setAnimPlaying(false); }
  function onStep() { if (!history || history.length === 0) { alert("No training history. Press Train."); return; } let next = Math.min(history.length - 1, currentStep + 1); setCurrentStep(next); setDisplayWeights(history[next]); }
  function onResetWeights() { const w = initEmptyWeights(2, 4); setWeights(w); setDisplayWeights(w); setHistory([]); setCurrentStep(0); onPause(); }

  useEffect(() => { if (history && history.length > 0) { const last = history[history.length - 1]; setWeights(JSON.parse(JSON.stringify(last))); } }, [history]);

  const sampleInputs = [[0, 0], [0, 1], [1, 0], [1, 1]];
  const actFunc = getActivationFunc(config.activation);
  const outputs = sampleInputs.map(inp => {
    const f = forward(inp, displayWeights, actFunc);
    return Number(f.outA.toFixed(3));
  });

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
          <Controls config={config} setConfig={setConfig} onTrain={onTrain} onPlay={onPlay} onPause={onPause} onStep={onStep} onResetWeights={onResetWeights} animPlaying={animPlaying} />
        </div>
        <div className="col-md-7 bg-light p-3 rounded shadow-sm">
          <WeightsEditor weights={weights} setWeights={setWeights} setDisplayWeights={setDisplayWeights} />
        </div>
      </div>

      {/* Neural Network + Outputs */}
      <div className="row mb-4">
        <div className="col-md-7 bg-white p-3 rounded shadow-sm">
          <PerceptronCanvas inputs={[1, 0]} weights={displayWeights} width={820} height={420} activation={actFunc} />
        </div>
        <div className="col-md-5 bg-white p-3 rounded shadow-sm">
          <h5>Sample Outputs</h5>
          {sampleInputs.map((inp, i) => <div key={i}>[{inp.join(", ")}] → {outputs[i]}</div>)}
          <div className="mt-3"><strong>Epoch:</strong> {currentStep} / {history.length > 0 ? history.length - 1 : 0}</div>
        </div>
      </div>

      {/* Info */}
      <div className="row">
        <div className="col bg-white p-3 rounded shadow-sm">
          <h5>Info</h5>
          <p>Learning Rate: {config.lr}</p>
          <p>Epochs: {config.epochs}</p>
          <p>Activation: {config.activation}</p>
          <hr />
          <p>Training uses backpropagation only for Sigmoid. For other activations, outputs and canvas reflect the selected activation in real-time.</p>
        </div>
      </div>
    </div>
  );
}
