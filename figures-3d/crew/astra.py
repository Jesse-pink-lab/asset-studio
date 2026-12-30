"""Asks ChatGPT 6.3 Astra (through the signed-in Codex program) for pictures of the character, several jobs, two at a time.

usage: python crew/astra.py JOB [JOB ...]      a JOB is a line of crew/jobs.json: {"name": {"prompt": [parts], "refs": [pictures]}}
Results: crew/refs/NAME.png
"""
import json, re, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
here = Path(__file__).resolve().parent; store = Path.home() / ".codex" / "generated_images"
jobs = json.loads((here / "jobs.json").read_text(encoding="utf-8"))
def one(name):
    j = jobs[name]; text = "\n\n".join((here / "prompts" / f"{p}.txt").read_text(encoding="utf-8").strip() for p in j["prompt"])
    prompt = "Use your image generation tool to make exactly one image, then stop. Do not write code, edit files or explain.\n\n" + text
    cmd = [shutil.which("codex.cmd") or shutil.which("codex"), "exec", "--skip-git-repo-check", "--json"]
    for r in j.get("refs", []): cmd += ["-i", str((here / r).resolve())]
    t0 = time.time(); run = subprocess.run(cmd + ["-"], input=prompt, text=True, encoding="utf-8", errors="replace", capture_output=True, cwd=tempfile.mkdtemp(prefix="astra_"), timeout=900)
    (here / "logs" / f"{name}.jsonl").write_text(run.stdout + "\n" + run.stderr, encoding="utf-8"); m = re.search(r'"thread_id"\s*:\s*"([0-9a-f-]+)"', run.stdout)
    new = sorted((store / m.group(1)).glob("*.png"), key=lambda p: p.stat().st_mtime) if m and (store / m.group(1)).exists() else []
    if not new: return f"{name} FAILED {run.returncode} {(run.stdout + run.stderr)[-500:]}"
    out = here / "refs" / f"{name}.png"
    if out.exists(): k = 1 + len(list((here / "refs").glob(f"{name}.old*.png"))); out.rename(out.with_name(f"{name}.old{k}.png"))
    shutil.copyfile(new[-1], out); return f"{name} {Image.open(out).size} {time.time() - t0:.0f}s"
with ThreadPoolExecutor(2) as pool:
    for line in pool.map(one, sys.argv[1:]): print(line, flush=True)
