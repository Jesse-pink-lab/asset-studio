"""Snaps: moments in which head, chest or hips speed up harder than people do. Prints for each movement the fastest head and the hardest acceleration of head, hips and elbows with its second."""
import sys, glob, os, numpy as np
sys.path[:0]=["art/motion","art"]
from rig import Rig, IX, wanted
from scipy.ndimage import gaussian_filter1d
rigs={}; rows=[]
for f in sorted(glob.glob("art/build/clips/*.npz")):
    w=os.path.basename(f)[:-4]; n,j=w.split("@")
    if not wanted(n,j): continue
    r=rigs.setdefault(n,Rig(n)); P=np.load(f)["P"].astype(float)*r.scale; o=[]
    for b in ("head","hips","foreL","foreR","handL","handR"):
        X=np.concatenate([P[:,IX[b]]]*3); X=X-np.linspace(0,1,1)[0]*0; v=np.gradient(X,axis=0)*60; a=np.linalg.norm(np.gradient(gaussian_filter1d(v,1.5,axis=0),axis=0)*60,axis=1)[len(P):2*len(P)]; s=np.linalg.norm(v,axis=1)[len(P):2*len(P)]; o.append((b,s.max(),a.max(),a.argmax()/60))
    rows.append((o[0][2],w,o))
for _,w,o in sorted(rows,reverse=True)[:26]: print(f"{w:22s}"," ".join(f"{b} {s:.1f} m/s {a:.0f} m/s2 at {t:.2f};" for b,s,a,t in o))
