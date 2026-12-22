"""Recover riders from order details (rider IDs were removed from the data).

Orders with the same partner, vehicle and age can belong to several riders. They are separated by
  1. movement: a rider's next restaurant is usually close to their last drop,
  2. timing: how long after the previous order the next one comes,
  3. the rating wave: every rider's rating is centre + 0.06 * sin(2 pi day / 63 + phase).
No delivery times are used, only the input columns of train + test. The organisers' ruling of 22 Dec
allows grouping and clustering on the input columns of the whole dataset, so each group is solved as a
whole. Features built on the riders (position, workload) still look back in time only.
Deterministic: fixed seeds and a fixed number of starts, no time limits.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
from multiprocessing import get_context
import numpy as np, pandas as pd

WAVE_P, WAVE_A = 63.0, 0.06
CLEAN = ["A_bicycle_28", "A_bicycle_18", "A_ev_21", "A_scooter_22", "A_motorcycle_31", "A_ev_20", "A_ev_29", "A_scooter_30"]
GE=np.array([5,10,15,20,30,45,60,90,180,300,480,720,1000.]) # gap bins
class Move:
    """movement and timing model learnt from known single riders (inputs only)"""
    def __init__(s,seqs):
        gap=np.concatenate([np.diff(t) for t,A,B in seqs]); hop=np.concatenate([np.hypot(*(A[1:]-B[:-1]).T) for t,A,B in seqs])
        lo=np.r_[0,GE]; hi=np.r_[GE,4000.]; ex=np.array([np.clip(gap-l,0,h-l).sum() for l,h in zip(lo,hi)]); b=np.searchsorted(GE,gap); n=np.bincount(b,minlength=len(lo))
        s.h=(n+.5)/(ex+1); s.lo=lo; s.H0=np.r_[0,np.cumsum(s.h*(hi-lo))[:-1]]; s.lh=np.log(s.h)
        s.w=np.zeros(len(lo)); s.s=2.2
        R=np.vstack([A-A.mean(0) for t,A,B in seqs]); s.bs=np.sqrt((R**2).sum(1).mean()/2)
        for _ in range(30):
            wt=s.w[b] if s.w.any() else np.full(len(b),.8); near=wt*np.exp(-hop**2/(2*s.s**2))/(2*np.pi*s.s**2); far=(1-wt)*.0045; p=near/(near+far)
            s.w=np.array([(p[b==k].sum()+4*p.mean())/((b==k).sum()+4) for k in range(len(lo))]).clip(.05,.99); s.s=np.sqrt((p*hop**2).sum()/p.sum()/2)
        s.lw=np.log(s.w); s.l1=np.log1p(-s.w)
def beam(t,A,B,K,M,home,rll,width=40):
    n=len(t); last=np.full((1,K),-1); score=np.zeros(1); par=np.zeros((n,width),np.int32); lab=np.zeros((n,width),np.int16); on=np.zeros(n,np.int16); tot=0.
    bg=-((A[:,None]-home[None])**2).sum(2)/(2*M.bs**2)-np.log(2*np.pi*M.bs**2); BB=np.vstack([B,[0,0]]); tt=np.append(t,t[0]-300.); ns=np.log(2*np.pi*M.s**2)
    for i in range(n):
        gap=t[i]-tt[last]; b=np.searchsorted(GE,gap); d2=((A[i]-BB[last])**2).sum(2)
        ll=np.logaddexp(M.lw[b]-d2/(2*M.s**2)-ns,M.l1[b]+bg[i]); ll=np.where(last<0,bg[i],ll)+M.lh[b]-M.H0[b]-M.h[b]*(gap-M.lo[b])
        if rll is not None: ll=ll+rll[i]
        S=(score[:,None]+ll).ravel(); m=min(width,len(S)); top=np.argpartition(-S,m-1)[:m]; top=top[np.argsort(-S[top])]
        pa,k=top//K,top%K; nl=last[pa].copy(); nl[np.arange(m),k]=i; _,u=np.unique(nl,axis=0,return_index=True); u.sort()
        last=nl[u]; ss=S[top][u]; tot+=ss[0]; score=ss-ss[0]; par[i,:len(u)]=pa[u]; lab[i,:len(u)]=k[u]; on[i]=k[0]
    path=np.zeros(n,np.int16); j=0
    for i in range(n-1,-1,-1): path[i]=lab[i,j]; j=par[i,j]
    return path,on,tot
PH=np.linspace(0,2*np.pi,24,endpoint=False)
def rll_of(r,t,W,step):
    v=W[:,0]+WAVE_A*np.sin(2*np.pi*t[:,None]/WAVE_P+W[:,1]); d=np.abs(r[:,None]-v)-step/2; return np.where(d<=0,0,-(d/.01)**2/2).clip(-9,0)
def fit_wave(r,t,step,cg):
    g=np.arange(len(r)) if len(r)<250 else np.linspace(0,len(r)-1,250).astype(int); S=WAVE_A*np.sin(2*np.pi*t[g][None]/WAVE_P+PH[:,None])
    d=np.abs(r[g][None,None]-cg[:,None,None]-S[None])-step/2; L=np.where(d<=0,-.02*np.abs(d+step/2),-(d/.01)**2/2).clip(-9,0).sum(2); a,b=np.unravel_index(L.argmax(),L.shape); return cg[a],PH[b]
def solve(t,A,B,K,M,r=None,step=None,starts=3,iters=5,seed=0,width=30):
    best=None; rng=np.random.default_rng(seed); usew=r is not None
    if usew: cg=np.arange(r.min()-step/2,r.max()+step/2+1e-9,step/10)
    for s0 in range(starts if K>1 else 1):
        home=A.mean(0)+rng.normal(0,2,(K,2)); 
        if usew:
            q=np.quantile(r+rng.uniform(-step/2,step/2,len(r)),(np.arange(K)+rng.uniform(.2,.8,K))/K); W=np.c_[q,rng.uniform(0,2*np.pi,K)]
            lab=np.abs(r[:,None]-W[:,0]).argmin(1)
            for _ in range(6):
                W=np.array([fit_wave(r[lab==k],t[lab==k]/1440,step,cg) if (lab==k).sum()>15 else W[k] for k in range(K)]); L=rll_of(r,t/1440,W,step); lab=(L+rng.gumbel(0,.05,L.shape)).argmax(1)
            home=np.array([A[lab==k].mean(0) if (lab==k).sum()>15 else home[k] for k in range(K)])
        old=-1e18
        for it in range(iters):
            path,on,tot=beam(t,A,B,K,M,home,rll_of(r,t/1440,W,step) if usew else None,width)
            if best is None or tot>best[0]: best=(tot,path,on)
            if tot-old<2: break
            old=tot
            for k in range(K):
                m=path==k
                if m.sum()>15:
                    home[k]=A[m].mean(0)
                    if usew: W[k]=fit_wave(r[m],t[m]/1440,step,cg)
    return best


_G = {}


def _init(g):
    _G.update(g)


def _one(k):
    t, A, B, r, g0, M = (_G[x] for x in ("t", "A", "B", "r", "g0", "M"))
    i = np.where(g0 == k)[0]
    i = i[np.argsort(t[i], kind="stable")]
    n, step = len(i), .1 if k[0] == "A" else .5
    K0 = max(1, round(n / 950))
    best = None
    for K in range(max(1, K0 - 1), K0 + 3):
        for s in range(1 if K == 1 else (4 if n < 1000 else 24)):
            tot, path, on = solve(t[i], A[i], B[i], K, M, r[i], step, starts=1, iters=8, seed=1000 * K + s, width=12)
            score = tot - 12 * len(np.unique(path))
            if best is None or score > best[0]:
                best = (score, path, K)
    return k, i, best[1], round(best[0])


def recover_riders(df, workers=4):
    """df: cleaned train + test rows with partner, veh, rider_age, rider_rating, tmin and coordinates."""
    t = df.tmin.values.astype(float)
    A = np.c_[df.restaurant_lat * 111, df.restaurant_lon * 106.4]
    B = np.c_[df.drop_lat * 111, df.drop_lon * 106.4]
    g0 = (df.partner + "_" + df.veh + "_" + df.rider_age.fillna(-1).astype(int).astype(str)).values.astype(str)

    def seq(k):
        i = np.where(g0 == k)[0]
        i = i[np.argsort(t[i], kind="stable")]
        return t[i], A[i], B[i]
    G = dict(t=t, A=A, B=B, r=df.rider_rating.values, g0=g0, M=Move([seq(k) for k in CLEAN]))
    sizes = pd.Series(g0).value_counts()
    groups = [k for k in sizes.index if not k.startswith("C")]      # partner C: one rider per group already
    out = g0.astype(object)
    with get_context("spawn").Pool(workers, _init, (G,)) as pool:
        for k, i, path, _ in pool.imap_unordered(_one, groups):
            out[i] = [f"{k}_{x}" for x in path]
    return out.astype(str)
