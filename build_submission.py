"""Build a local submission from selected source, datasets and trusted model assets."""
import hashlib
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parent
folders = ["backend/app","backend/tests","backend/adaptive_ml","backend/operational_ml",
           "deploy_fireline","simulation/sim","simulation/agents","frontend/src","frontend/dist",
           "frontend/public","organizer_dataset","FIRELINE_Mountain_Test","Fireline_Training_Dataset_v2",
           "mission-evidence"]
single = ["README.md","MISSION-REPORT.md","start_fireline.ps1","start_offline.ps1","build_submission.py",
          "backend/requirements.txt","backend/requirements-tested.txt","backend/compare_command.py","frontend/index.html","frontend/package.json",
          "frontend/package-lock.json","frontend/vite.config.ts","frontend/tsconfig.json","frontend/tsconfig.node.json",
          "frontend/tsconfig.app.json","mission_acceptance.py","regional_acceptance.py",
          "paired-CAL01.json","paired-CAL01-360.json","paired-CAL01-720.json"]
paths = {root / name for name in single}
for folder in folders:
    for path in (root / folder).rglob("*"):
        if path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts and path.suffix not in {".log",".pyc"}:
            paths.add(path)
required = ["frontend/dist/index.html","backend/operational_ml/model.joblib","backend/adaptive_ml/model.joblib",
            "deploy_fireline/models/ignition_model.pkl","FIRELINE_Mountain_Test/core_reference/terrain.csv",
            "organizer_dataset/core_reference/terrain.csv"]
for name in required:
    if root/name not in paths:
        raise FileNotFoundError(name)
out = root / "FIRELINE-Mission-01.zip"
manifest = []
with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(paths):
        name = path.relative_to(root).as_posix()
        data = path.read_bytes()
        archive.writestr("FIRELINE/"+name,data)
        manifest.append(hashlib.sha256(data).hexdigest()+"  "+name)
    archive.writestr("FIRELINE/SHA256SUMS.txt","\n".join(manifest)+"\n")
with zipfile.ZipFile(out) as archive:
    assert archive.testzip() is None
print(out, len(paths), "files", out.stat().st_size, "bytes")
