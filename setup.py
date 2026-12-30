"""Run once:  python setup.py     checks Python, Blender and the packages, and unpacks the body generator into vendor/."""
import importlib.util,subprocess,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent;need={'numpy':'numpy','PIL':'pillow','cv2':'opencv-python'}
miss=[p for m,p in need.items() if not importlib.util.find_spec(m)]
if miss:sys.exit('Missing packages. Run:  '+sys.executable+' -m pip install '+' '.join(miss))
to=ROOT/'vendor/bl/extensions/user_default/mpfb'
if not (to/'blender_manifest.toml').exists():
    print('unpacking the body generator MPFB ...');to.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(ROOT/'assets/characters/mpfb.zip') as z:z.extractall(to)
sys.path.insert(0,str(ROOT/'studio'));import make
v=subprocess.run([make.BLENDER,'--version'],capture_output=True,text=True).stdout.split('\n')[0];print('found',v or make.BLENDER)
if '5.2' not in v:print('Note: the studio was built with Blender 5.2. Other versions may work or not.')
r=subprocess.run([make.BLENDER,'-b','--factory-startup','--python-expr',"import addon_utils;print('MPFB',bool(addon_utils.enable('bl_ext.user_default.mpfb',default_set=True)))"],env=make.ENV,capture_output=True,text=True,errors='replace')
if 'MPFB True' not in r.stdout:sys.exit('The body generator does not start in Blender:\n'+(r.stdout+r.stderr)[-1500:])
print('Ready. Try:  python studio/make.py labourer --only hammer      then:  python studio/show.py labourer hammer')
