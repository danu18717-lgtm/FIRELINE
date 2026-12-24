"""Reproduce a paired study using the dashboard's own simulation path."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
from app.api.routes import reference, command_compare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="organizer_dataset")
    parser.add_argument("--scenario", default="CAL01")
    parser.add_argument("--checkpoint", type=int, default=30)
    parser.add_argument("--mode", default="operational_ml")
    parser.add_argument("--minutes", type=int, choices=[30,60,180,360,720], default=60)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42,43,44])
    parser.add_argument("--output", type=Path, default=Path("comparison-results.json"))
    args = parser.parse_args()
    key = reference(args.dataset)["dataset_id"]
    study = dict(dataset=args.dataset, scenario=args.scenario, checkpoint=args.checkpoint,
                 mode=args.mode, minutes=args.minutes, runs=[])
    for seed in args.seeds:
        rows = command_compare(key, dict(scenario=args.scenario, checkpoint=args.checkpoint,
                               mode=args.mode, steps=args.minutes//10, seed=seed))
        study["runs"].extend(rows)
        print(seed, [(r["strategy"], r["affected"], r["contained"]) for r in rows], flush=True)
    args.output.write_text(json.dumps(study, indent=2), encoding="utf-8")
