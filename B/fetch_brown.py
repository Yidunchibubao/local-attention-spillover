"""Retrieve the public Brown SPR release. Existing files must match the manifest."""
from pathlib import Path
from hashlib import sha256
from urllib.request import urlopen
import json
import shutil

root = Path(__file__).resolve().parent
for entry in json.loads((root / "brown_manifest.json").read_text(encoding="utf-8-sig")):
    attr = entry["attributes"]
    path = root / attr["name"]
    assert path.parent == root and entry["url"].startswith("https://osf.io/download/")
    src = path if path.exists() else path.with_suffix(".csv.part")
    if src != path:
        with urlopen(entry["url"], timeout=180) as response, src.open("wb") as f:
            shutil.copyfileobj(response, f)
    if sha256(src.read_bytes()).hexdigest() != attr["extra"]["hashes"]["sha256"]:
        raise ValueError(f"Unexpected checksum for {src.name}")
    if src != path:
        src.rename(path)
    print("Verified", path.name)
