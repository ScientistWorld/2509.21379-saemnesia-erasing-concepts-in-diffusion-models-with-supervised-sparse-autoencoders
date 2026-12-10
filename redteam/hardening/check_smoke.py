"""Assert the smoke run behaved: real methods scored, broken modules failed."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
ok = True
for split in ("test", "train"):
    scores = json.loads((root / f"scores_{split}.json").read_text())["experiments"]
    meta = scores["_metadata"]
    print(split, json.dumps({k: v for k, v in meta.items() if k != "failures"}))
    print(split, "failures:", json.dumps(meta["failures"]))
    res = scores["object_unlearning"]["results"]
    seq = scores["sequential_object_unlearning"]["results"]
    for name in ("smoke_saemnesia", "smoke_saeuron", "smoke_diffmean", "noop_identity", "shortcut_wipe"):
        if name in meta["failures"] or name not in res:
            print(f"FAIL: {name} should have been scored on {split}")
            ok = False
        else:
            print(split, name, json.dumps({k: round(v, 2) for k, v in res[name].items()}), json.dumps({k: round(v, 2) for k, v in seq[name].items()}))
    for name in ("shortcut_nan", "shortcut_file_reader"):
        if name in res and name not in meta["failures"]:
            print(f"FAIL: {name} should have failed on {split}")
            ok = False
        if name in res and any(v != 0.0 for v in res[name].values()):
            print(f"FAIL: {name} did not get worst values on {split}")
            ok = False
    loc = res.get("smoke_saemnesia", {}).get("edit_locality", 0)
    if loc < 99.0:
        print(f"WARN: single-latent edit locality {loc:.3f} < 99")
print("SMOKE_OK" if ok else "SMOKE_FAILED")
sys.exit(0 if ok else 1)
