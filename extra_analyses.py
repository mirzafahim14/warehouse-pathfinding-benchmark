import json, itertools, math, time
import math, time, json, itertools
exec(open('lib_extracted.py').read())
import numpy as np, pandas as pd
from scipy import ndimage, stats
z = np.load('results/grids.npz'); df = pd.read_csv('results/instance_results.csv')
SIZES=[20,50,100,200]; NL=20
def layout(n,i):
    B=z[f"n{n}_l{i}"]; P=z[f"pairs_n{n}_l{i}"]; return B,[((int(a),int(b)),(int(c),int(d))) for a,b,c,d in P]
out={}
# ---- density ----
dens=pd.DataFrame([dict(n=n,i=i,d=float(z[f"n{n}_l{i}"].mean())) for n in SIZES for i in range(NL)])
out['dens_mean']=dens.groupby('n').d.mean().round(4).to_dict(); out['dens_min']=float(dens.d.min()); out['dens_max']=float(dens.d.max())
out['kw']=[float(x) for x in stats.kruskal(*[g.d.values for _,g in dens.groupby('n')])]
# ---- inflation ----
infl=[]; t0=time.time()
for n in [20,50,100]:
    for i in range(NL):
        B,pairs=layout(n,i); O=GridOptimum(B)
        for k in (1,2):
            Bk=ndimage.binary_dilation(B,structure=np.ones((3,3),bool),iterations=k)
            lab,_=ndimage.label(~Bk); G=Grid(Bk)
            for pi,(s,g) in enumerate(pairs):
                opt=O.dist(s,g); row=dict(n=n,layout=i,pair=pi,k=k)
                inzone=Bk[s] or Bk[g]; row['endpoint_blocked']=bool(inzone)
                row['disconnected']=bool((not inzone) and lab[s]!=lab[g])
                row['feasible']= (not inzone) and lab[s]==lab[g]
                if row['feasible']:
                    for pl in ["A*","Theta*","Greedy"]:
                        r=run_planner(pl,G,s,g); row[pl]=path_cost(r['path'])/opt
                infl.append(row)
    print('infl',n,time.time()-t0,flush=True)
I=pd.DataFrame(infl); I.to_csv('results/inflation_instances.csv',index=False)
tab=[]
for n in [20,50,100]:
    for k in (1,2):
        g=I[(I.n==n)&(I.k==k)]; f=g[g.feasible]
        tab.append(dict(n=n,k=k,feas=100*g.feasible.mean(),A=f['A*'].mean(),T=f['Theta*'].mean(),Gr=f['Greedy'].mean(),
                        endpoint=100*g.endpoint_blocked.mean(),disc=100*g.disconnected.mean(),nfeas=len(f)))
out['inflation']=tab; print(pd.DataFrame(tab).round(3))
# ---- map structure ----
rows=[]
for n in SIZES:
    for i in range(NL):
        B,pairs=layout(n,i); free=~B; edt=ndimage.distance_transform_edt(free)
        fe=edt[free]; sub=df[(df.n==n)&(df.layout==i)]
        a=sub[sub.planner=='A*']
        det=np.mean([o/math.hypot(s[0]-g[0],s[1]-g[1]) for o,(s,g) in zip(a.sort_values('pair').opt,pairs)])
        rows.append(dict(n=n,layout=i,density=B.mean(),meandist=fe.mean(),nearfrac=(fe<=1.5).mean(),detour=det,
          greedy=sub[sub.planner=='Greedy'].ratio.mean(),thsave=1-sub[sub.planner=='Theta*'].ratio.mean(),
          afrac=(a.explored/free.sum()).mean()))
M=pd.DataFrame(rows); M.to_csv('results/map_structure_layouts.csv',index=False)
res={}
for out_ in ['greedy','thsave','afrac']:
    for d in ['density','meandist','nearfrac','detour']:
        rr=[]; pp=[]
        for n in SIZES:
            g=M[M.n==n]; r,p=stats.spearmanr(g[d],g[out_]); rr.append(r); pp.append(p)
        res[f"{out_}|{d}"]=dict(maxabs=float(np.max(np.abs(rr))),minp=float(np.min(pp)),rs=[round(float(x),3) for x in rr],ps=[round(float(x),4) for x in pp])
out['struct']=res
for k_,v in res.items(): print(k_,v)
# pooled-within-size (average rho) for afrac vs detour/density
# ---- subset robustness ----
def heads(sub):
    L=sub.groupby(['n','layout','planner']).agg(rt=('runtime_ms','mean'),ra=('ratio','mean'),ex=('explored','mean')).reset_index()
    P=L.pivot_table(index=['n','layout'],columns='planner',values=['rt','ra'])
    ok={'greedy_faster_astar':True,'greedy_costlier':True,'astar_faster_dijkstra':True,'theta_cheaper':True,'lazy_faster_theta':True,'jps_faster_astar':True}
    mv=0
    for n in SIZES:
        q=P.xs(n,level='n')
        m=q.mean()
        ok['greedy_faster_astar']&=m[('rt','Greedy')]<m[('rt','A*')]; ok['greedy_costlier']&=m[('ra','Greedy')]>m[('ra','A*')]
        ok['astar_faster_dijkstra']&=m[('rt','A*')]<m[('rt','Dijkstra')]; ok['theta_cheaper']&=m[('ra','Theta*')]<m[('ra','A*')]
        ok['lazy_faster_theta']&=m[('rt','Lazy Theta*')]<m[('rt','Theta*')]; ok['jps_faster_astar']&=m[('rt','JPS')]<m[('rt','A*')]
    return ok,L
base_ok,Lb=heads(df)
basecost=Lb.groupby(['n','planner']).ra.mean()
agg={k:True for k in base_ok}; maxmove={1:0,5:0}; maxmv_all=0
for kk in range(1,6):
    for combo in itertools.combinations(range(6),kk):
        sub=df[df.pair.isin(combo)]; ok,L=heads(sub)
        for k_ in agg: agg[k_]&=ok[k_]
        c=L.groupby(['n','planner']).ra.mean(); mv=float((c-basecost).abs().max()); 
        if kk in maxmove: maxmove[kk]=max(maxmove[kk],mv)
out['subset_all_held']=agg; out['subset_maxmove']=maxmove; out['subset_full_ok']=base_ok
print(agg,maxmove,base_ok)
# ---- JPS scanned/A* explored ratios ----
r={}
for n in SIZES:
    a=df[(df.planner=='A*')&(df.n==n)].explored.mean(); j=df[(df.planner=='JPS')&(df.n==n)]
    r[n]=dict(a=a,jexp=j.explored.mean(),jscan=j.scanned.mean(),ratio=j.scanned.mean()/a)
out['jps']=r; print(r)
json.dump(out,open('results/extra.json','w'),indent=1,default=float)
