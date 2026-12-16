"""Experiment A depth comparison: S/N per injected e-/s of the scan stack against drift rate (S73 test tile)."""
import sys, json, numpy as np
sys.path.insert(0,'src')
import pipeline as P, fastsearch as FS
p='data/binned/tess-s0073-1-3_82.927795_38.820363_120x80_astrocut.npz'
t,f,w,h=P.load_cutout(p); H,W=f.shape[1:]
tref=0.5*(t.min()+t.max()); sm=P.star_model_for(p,w,H,W,tref)
tb,img,sig,pix=P.preprocess(t,f,star_model=sm,donut=False)
cube0=FS.Cube(tb,img,sig,pix,tref,1.0,group=4)
_,_,norm=FS.search_grid(cube0,P.velocity_grid(179.3,rmin=0.03,rmax=1.0,step=0.04),topk=6)
print('norm',norm,flush=True)
rng=np.random.default_rng(3); pos=[(rng.uniform(15,105),rng.uniform(12,68)) for _ in range(8)]
F=2.0; out=[]
for rate in (0.5,0.15,0.1,0.06,0.03):
  sn=[]
  for k in range(0,8,4):        # 4 objects per run, well separated
    fi=f
    for x0,y0 in pos[k:k+4]: fi=P.inject(t,fi,x0,y0,-rate,0.0,tref,F)
    tb,img,sg,px=P.preprocess(t,fi,star_model=sm,donut=False)
    s=FS.Cube(tb,img,sg,px,tref,1.0,group=4).sn(-rate,0.0)
    s0=cube0.sn(-rate,0.0)
    for x0,y0 in pos[k:k+4]:
      yi,xi=int(round(y0)),int(round(x0)); sn.append(float((s-s0)[yi-1:yi+2,xi-1:xi+2].max()/norm))
  r=dict(rate=rate,flux_es=F,sn_each=[round(v,2) for v in sn],sn_med=round(float(np.median(sn)),2),sn_per_es=round(float(np.median(sn))/F,3))
  print(json.dumps(r),flush=True); out.append(r)
json.dump(dict(tile=p,norm=float(norm),positions=pos,results=out),open('results/stationary/scan_depth_s073.json','w'),indent=1)
