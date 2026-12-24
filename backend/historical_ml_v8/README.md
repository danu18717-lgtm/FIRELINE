# FIRELINE V8 Calibrated

Standalone historical wildfire prediction engine.

## Architecture

- V5 U-Net: 65%
- V7 Residual U-Net: 35%
- Total parameters: 3,951,266
- Isotonic Regression probability calibration

## Prediction scope

- Spatial resolution: 1,000 metres per cell
- Prediction horizon: 24 hours
- Grid size: 64 x 64
- Input channels: 19
- Task: Next-day fire presence conditioned on environmental
  conditions and previous fire observations.

This model is not an unconditional ignition predictor and
does not directly support 100-metre, 10-minute propagation.

## Held-out historical test performance

- Accuracy: 98.0332%
- Raw ROC-AUC: 94.5287%
- Raw Average Precision: 37.2889%
- Precision: 32.9552%
- Recall: 55.0106%
- F1 score: 41.2179%
- IoU: 25.9588%
- Calibrated Brier score: 0.0095105

Accuracy must be interpreted alongside severe class imbalance.

## Calibration

Isotonic Regression reduced the test Brier score by 34.94%.

The model returns calibrated probabilities for visualization
and raw scores for classification.

Original operating thresholds must not be applied directly
to calibrated probabilities.

## Installation

Create an isolated Python virtual environment.

Install dependencies using requirements.txt as a reference.

PyTorch installation may require a platform-specific CPU
or CUDA wheel.

Linux CPU and GPU inference have been verified.
Windows installation and dependency compatibility must
be tested separately.

## Basic usage

Run from the extracted package directory:

    from fireline.inference import FirelineV8Engine

    engine = FirelineV8Engine(device="cpu")

    print(engine.metadata())

For preprocessed inputs:

    result = engine.predict_preprocessed(features)

For compatible raw environmental inputs:

    result = engine.predict_raw(raw_patch)

The raw patch must contain the original required environmental
features, with the original units and 64 x 64 spatial shape.

Do not substitute unrelated features or silently rescale
100-metre operational data into this historical model.

## Smoke test

    python tests/smoke_test.py

## Security

Only load trusted model and calibration artifacts.
The joblib calibrator uses pickle-based serialization.

## Deployment status

- Standalone inference: Verified
- Linux CPU inference: Verified
- GPU inference: Verified
- Full historical prediction parity: Verified
- Windows compatibility: Pending
- Backend integration: Pending
- Fresh external validation: Pending

This is a research and decision-support model, not an
independently certified emergency forecasting system.
