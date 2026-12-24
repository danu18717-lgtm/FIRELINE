# FIRELINE | Ooty Hacks 2026 · Mission 01

A local 64 × 64 wildfire simulator with ten-minute steps, 100 m cells, 16 geographic units and capacity-limited dispatch. This is a simulation and evaluation tool. It has no connection to real firefighting systems.

## Run the submission

Extract the complete ZIP. On Windows use Python 3.13 with the tested dependencies. In PowerShell from the extracted FIRELINE folder run these commands once if the dependencies are missing.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements-tested.txt
```

The first installation can require internet access. The ZIP includes the built dashboard, datasets and model artifacts. Node, remote APIs, map tiles and a continuous internet connection are unnecessary at runtime.

```powershell
.\start_offline.ps1
```

Open [the dashboard](http://127.0.0.1:8000/) after Uvicorn reports startup complete. Keep the terminal open. Stop it with Ctrl+C. If the API is already running, use that server or stop it before restarting. On other platforms install the same requirements and run `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000` from backend.

## Five-minute demonstration

1. Mountain Test starts at CAL01 checkpoint 30. Select Initialize, then +10m. The stations stop reporting at step 30. The weather strip shows observation age.
2. Select Organizer in Dataset, choose CAL01 and the 300-minute checkpoint, then Generate Environment. This is the core dataset. Initialize and use Forest layer → Spread. Click a regional network link. The 10, 30 and 60 minute controls change the forecast overlay.
3. Select Frontline or another containment strategy. Inspect actual targets, capacity and recommendations. No dispatch clears assignments. Pause for comparison.
4. Open Compare strategies. Select 60 minutes and three paired seeds. Export the CSV. The comparison restarts at the chosen checkpoint without changing the live session. Long runs can take minutes per seed.
5. Switch to Synthetic training and initialize. Select Ignition susceptibility to inspect the independent model in its supported domain. The separate analysis workspace remains available from the sidebar.
6. For compatible terrain without fire observations, generate the environment and choose Place ignition. Click a vegetated cell and initialize. This is explicitly a manual scenario.

## Reproduce and extend

- [Methods, results and limitations](MISSION-REPORT.md)
- Run `python -m pytest -q tests` from backend with the installed environment.
- Run `python compare_command.py --minutes 60 --seeds 42 43 44` from backend. For the long run use `--minutes 720 --seeds 42`. Set `--output` to keep multiple outputs.
- To reproduce model training on a separate working copy, run `python operational_ml/train_propagation.py` then `python adaptive_ml/train_adaptive.py` from backend. These scripts overwrite model outputs. The release retains the existing weights.
- For frontend development use Node 24. Run `npm ci`, `node --test src/utils/*.test.mjs`, then `npm run build` from frontend. The development launcher start_fireline.ps1 uses the Python launcher and an installed npm dependency tree on ports 8000 and 5173.
- With Playwright and Chromium installed separately, run `python mission_acceptance.py` from this folder against the bundled dashboard. It blocks non-loopback browser requests. Run `python build_submission.py` to recreate the archive after rebuilding the UI.
- SHA256SUMS.txt identifies the packaged files. Use only trusted local model artifacts. The uploader accepts dataset files, never user-supplied model code.

## Research and Technical References

**InnovateX · OOTY HACKS 2026** · [Research guide](research/README.md)

- [Architecture traceability](research/ARCHITECTURE_TRACEABILITY.md) and [methodology](research/METHODOLOGY_JUSTIFICATION.md)
- [Experiments and limitations](research/MODEL_EXPERIMENTS.md) and [original evidence](research/evidence/README.md)
- [Academic papers](research/RESEARCH_PAPERS.md), [BibTeX](research/REFERENCES.bib) and [licensed PDFs](research/papers/README.md)
- [Dataset attribution](research/DATASET_REFERENCES.md), [libraries](research/OPEN_SOURCE_REFERENCES.md) and [rights](research/LICENSE_AND_ATTRIBUTION.md)
- [Verification report](research/REFERENCE_VERIFICATION.md)

This retrospective review distinguishes next-day historical segmentation, ten-minute transitions and synthetic ignition. Field performance remains unverified.
