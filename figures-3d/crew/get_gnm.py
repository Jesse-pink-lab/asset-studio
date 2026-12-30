"""Downloads GNM, Google's model of head and body (Apache License 2.0), which man.py and export.py need: 134 MB, straight from Google, each file checked.

python crew/get_gnm.py      -> third_party/weights/gnm_body.npz, gnm_head.npz and third_party/gnm/gnm/shape/data/semantic_sampler/expression_decoder_model.npz
"""
import hashlib, urllib.request; from pathlib import Path
root = Path(__file__).resolve().parents[1]; HF = "https://huggingface.co/google/gnm-v4/resolve/8d61589a34a9d2edbaf29a36bf280421f3aab632/v4_0/"; GH = "https://raw.githubusercontent.com/google/GNM/69a73d4e70c0daacdb2af9e71cc8e52260868781/"
FILES = {
    "third_party/weights/gnm_body.npz": (HF + "gnm_body.npz", "262c7a3ff1a3b28926b3b251324a58c465eace7a8d1950c9da28f41db3556353"),
    "third_party/weights/gnm_head.npz": (HF + "gnm_head.npz", "89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44"),
    "third_party/gnm/gnm/shape/data/semantic_sampler/expression_decoder_model.npz": (GH + "gnm/shape/data/semantic_sampler/expression_decoder_model.npz", "c49f8c409bb179ead7765aaea1606eaf3b7d2220064f8bdfe3db4a1b833eec4a"),
    "third_party/gnm/LICENSE": (GH + "LICENSE", None),
}
for name, (url, want) in FILES.items():
    f = root / name
    if f.exists() and (want is None or hashlib.sha256(f.read_bytes()).hexdigest() == want): print("there already:", name); continue
    f.parent.mkdir(parents=True, exist_ok=True); print("downloading", name, "...", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python"}), timeout=120) as r: b = r.read()
    if want and hashlib.sha256(b).hexdigest() != want: raise SystemExit(f"{name}: what came is not the file it should be. Nothing was saved.")
    f.write_bytes(b); print("  ", round(len(b) / 1e6, 1), "MB, checked" if want else "MB")
