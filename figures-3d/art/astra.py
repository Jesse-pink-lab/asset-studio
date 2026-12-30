"""Asks ChatGPT 6.3 Astra (through the signed-in Codex CLI) for one image and files it under art/refs.

usage: python art/astra.py NAME PROMPT_FILE [reference.png ...]
"""
import json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

root = Path(__file__).resolve().parent
name, prompt_file, refs = sys.argv[1], Path(sys.argv[2]), [str(Path(p).resolve()) for p in sys.argv[3:]]
prompt = "Use your image generation tool to make exactly one image, then stop. Do not write code, edit files or explain.\n\n" + prompt_file.read_text(encoding="utf-8")
store = Path.home() / ".codex" / "generated_images"
before = {p for p in store.rglob("*.png")} if store.exists() else set()
work = Path(tempfile.mkdtemp(prefix="astra_"))
cmd = [shutil.which("codex.cmd") or shutil.which("codex"), "exec", "--skip-git-repo-check", "--json"]
for r in refs:
    cmd += ["-i", r]
cmd += ["-"]
t0 = time.time()
run = subprocess.run(cmd, input=prompt, text=True, encoding="utf-8", errors="replace", capture_output=True, cwd=work, timeout=900)
(root / "logs").mkdir(exist_ok=True)
(root / "logs" / f"{name}.jsonl").write_text(run.stdout + "\n" + run.stderr, encoding="utf-8")
thread = re.search(r'"thread_id"\s*:\s*"([0-9a-f-]+)"', run.stdout)
new = []
if thread and (store / thread.group(1)).exists():
    new = sorted((store / thread.group(1)).glob("*.png"), key=lambda p: p.stat().st_mtime)
if not new:
    new = sorted({p for p in store.rglob("*.png")} - before, key=lambda p: p.stat().st_mtime) if store.exists() else []
if not new:
    print(name, "FAILED", run.returncode, (run.stdout + run.stderr)[-600:])
    sys.exit(1)
out = root / "refs" / f"{name}.png"
out.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(new[-1], out)
from PIL import Image
print(name, Image.open(out).size, f"{time.time() - t0:.0f}s")
