"""The strip maker of art/hero/kit.py, taken by name: art/ has other modules called the same as mine."""
import importlib.util as u, sys; from pathlib import Path
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root / "art/hero"), str(root / "art/motion"), str(root / "art")]
m = u.spec_from_file_location("hero_kit", root / "art/hero/kit.py"); kit = u.module_from_spec(m); m.loader.exec_module(kit); ribbon, quads = kit.ribbon, kit.quads
for q in (str(root / "art/hero"), str(root / "art/motion")):
    while q in sys.path: sys.path.remove(q)
