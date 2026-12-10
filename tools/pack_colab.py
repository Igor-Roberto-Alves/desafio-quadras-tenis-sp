"""Empacota o dataset de ajuste fino (data/finetune, gerado por `make finetune-data`) para treinar
no Google Colab com GPU: dist/finetune_dataset.zip. O yaml dentro do zip aponta para /content/finetune.

    uv run python tools/pack_colab.py            # ou: make finetune-pack
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

SRC, OUT = Path("data/finetune"), Path("dist/finetune_dataset.zip")


def main() -> None:
    if not (SRC / "dataset.yaml").exists():
        sys.exit("data/finetune/dataset.yaml não existe: rode `make finetune-data` antes")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    yaml_txt = (SRC / "dataset.yaml").read_text().splitlines()
    yaml_txt = [("path: /content/finetune" if l.startswith("path:") else l) for l in yaml_txt]
    n = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_STORED) as z:          # jpg já é comprimido
        z.writestr("finetune/dataset.yaml", "\n".join(yaml_txt) + "\n")
        for p in sorted(SRC.rglob("*")):
            if p.is_file() and p.suffix in {".jpg", ".txt", ".csv", ".json"}:
                z.write(p, Path("finetune") / p.relative_to(SRC)); n += 1
    h = hashlib.sha256(OUT.read_bytes()).hexdigest()[:16]
    info = {"zip": str(OUT), "files": n, "mb": round(OUT.stat().st_size / 1e6, 1), "sha256_16": h}
    Path("dist/finetune_dataset.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
