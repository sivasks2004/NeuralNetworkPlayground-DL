// Controls.jsx
import React, { useState } from "react";

export default function Controls({
  config,
  setConfig,
  onTrain,
  onPlay,
  onPause,
  onStep,
  onResetWeights,
  animPlaying,
}) {
  const [local, setLocal] = useState(config);

  function updateLocal(next) {
    const merged = { ...local, ...next };
    setLocal(merged);
    setConfig(merged);
  }

  const activations = ["Sigmoid", "Step", "Tanh", "ReLU", "LeakyReLU", "Linear"];

  return (
    <div style={{ padding: 12 }}>
      <h3>Controls</h3>
      <div style={{ marginTop: 14 }}>
        <small>
          Note: Training uses Sigmoid activation. Selecting other activations disables training, but the
          canvas still shows saved histories and updates outputs dynamically.
        </small>
      </div>
      {/* Activation Dropdown */}
      <label style={{ fontWeight: 600, display: "block", marginTop: 8 }}>Activation</label>
      <select value={local.activation} onChange={(e) => updateLocal({ activation: e.target.value })}>
        {activations.map((act) => (
          <option key={act}>{act}</option>
        ))}
      </select>

      {/* Learning Rate */}
      <label style={{ fontWeight: 600, display: "block", marginTop: 8 }}>Learning Rate</label>
      <input
        type="number"
        step="0.01"
        value={local.lr}
        onChange={(e) => updateLocal({ lr: Number(e.target.value) })}
      />

      {/* Epochs */}
      <label style={{ fontWeight: 600, display: "block", marginTop: 8 }}>Epochs</label>
      <input
        type="number"
        value={local.epochs}
        onChange={(e) => updateLocal({ epochs: Number(e.target.value) })}
      />

      {/* Buttons */}
      <div style={{ marginTop: 12, display: "flex", gap: 8 }}>
        <button
          onClick={() => {
            if (local.activation !== "Sigmoid") {
              alert("Training only works with Sigmoid activation. Switch to Sigmoid to train.");
            } else onTrain();
          }}
        >
          Train
        </button>
        <button onClick={() => onPlay()} disabled={animPlaying}>
          Play ▶
        </button>
        <button onClick={() => onPause()} disabled={!animPlaying}>
          Pause ⏸
        </button>
        <button onClick={() => onStep()}>Step ⏭</button>
      </div>

      {/* Reset */}
      <div style={{ marginTop: 12 }}>
        <button onClick={() => onResetWeights()}>Reset Weights</button>
      </div>

      {/* Note */}
      
    </div>
  );
}
