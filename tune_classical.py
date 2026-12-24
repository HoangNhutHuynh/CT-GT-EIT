"""Settings of the classical methods, chosen on 18 slices of the validation scans 3 and 9 (every ninth slice).

    python tune_classical.py 0        writes results16/tune_classical0.csv; run again with 1 for the other half
"""
import csv, json, os, sys, time
import numpy as np, scipy.io as sio, torch
torch.set_num_threads(1)
from robustness import *
U=''; part=int(sys.argv[1]); out=f'results16/tune_classical{part}.csv'
names=json.load(open(U+'cache16/splits.json'))['val'][3::9][part::2]; mats={}
LAM=[.2,.1,.05,.03,.02,.01,.005,.002,.001,.0005,.0002]; TVW=[3e-8,1e-7,3e-7,1e-6,3e-6,1e-5,2e-5,3e-5,1e-4,3e-4]  # the last four: 1 % noise only
for nme in names:
    t=time.time(); s,z=int(nme[1:4]),int(nme[5:])
    if s not in mats: mats[s]=sio.loadmat(U+f'Covid/scan_{s-1:03d}_all_slices.mat')
    sl,m,v0,J=build_slice(mats[s],s,z); f=Mesh(sl.o,.003,.018,1,iters=25); st={}; t1=time.time()-t
    US=simulate(sl,f,['fine','n0.1','n0.5','n1.0'],np.random.default_rng(1000*s+z),st); y=sl.label(m.cen); rast=torch.from_numpy(raster_index(m.n,m.e)).long().view(1,-1); tv=TV(m,v0,J); R=[]
    for c,u in US.items():
        for l in LAM: R.append(dict(name=nme,cond=c,method='onestep',w=l)|score(1+gn_matrix(J,l)@u,y,m,rast))
        for a in TVW: R.append(dict(name=nme,cond=c,method='tv',w=a)|score(tv.solve(u,a),y,m,rast))
    new=not os.path.exists(out)
    with open(out,'a',newline='') as g:
        w=csv.DictWriter(g,list(R[0])); 
        if new: w.writeheader()
        w.writerows(R)
    print(nme,len(y),round(t1),round(time.time()-t),st,flush=True)
