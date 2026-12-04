import os; os.makedirs('figs', exist_ok=True)
import heapq
import numpy as np, pandas as pd, math, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
exec(open('lib_extracted.py').read())
plt.rcParams.update({'font.size':7,'axes.linewidth':0.6,'font.family':'serif','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
df=pd.read_csv('results/instance_results.csv'); ci=pd.read_csv('results/bootstrap_cis.csv')
SZ=[20,50,100,200]; PL=["Dijkstra","A*","Greedy","Theta*","Lazy Theta*","JPS"]
col={"Dijkstra":"#0072B2","A*":"#E69F00","Greedy":"#009E73","Theta*":"#D55E00","Lazy Theta*":"#CC79A7","JPS":"#555555"}
mk={"Dijkstra":"o","A*":"s","Greedy":"^","Theta*":"D","Lazy Theta*":"v","JPS":"x"}
ls={p:('--' if p=="JPS" else '-') for p in PL}
# ---- Fig 2 ----
fig,ax=plt.subplots(1,3,figsize=(7.16,1.85))
for a,(met,yl,log,t) in zip(ax,[("explored","Explored nodes",True,"(a)"),("cost","Cost / grid optimum",False,"(b)"),("alloc","Peak Python allocation (KiB)",True,"(c)")]):
    for p in PL:
        g=ci[(ci.planner==p)&(ci.metric==met)].sort_values('n')
        a.plot(range(4),g['mean'],color=col[p],marker=mk[p],ms=3.2,lw=1,ls=ls[p],label=p if p!="Greedy" else "Greedy")
        a.fill_between(range(4),g.lo,g.hi,color=col[p],alpha=0.18,lw=0)
    a.set_xticks(range(4)); a.set_xticklabels(SZ); a.set_xlabel("Grid side $n$"); a.set_ylabel(yl)
    if log: a.set_yscale('log')
    a.text(0.02,0.96,t,transform=a.transAxes,va='top',fontweight='bold')
    a.grid(alpha=0.25,lw=0.4)
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=6,frameon=False,bbox_to_anchor=(0.5,1.02),handlelength=2.2)
fig.tight_layout(rect=(0,0,1,0.85),w_pad=1.2); fig.savefig('figs/fig_main_v5.pdf'); plt.close(fig)
# ---- Fig 3 ----
fig,ax=plt.subplots(1,3,figsize=(7.16,1.5))
a=df[df.planner=='A*'].set_index(['n','layout','pair']).cost
gr=df[df.planner=='Greedy'].set_index(['n','layout','pair']); th=df[df.planner=='Theta*'].set_index(['n','layout','pair'])
def box(axx,data,t,yl):
    bp=axx.boxplot(data,showfliers=False,widths=0.55,patch_artist=True,medianprops=dict(color='k',lw=1),whiskerprops=dict(lw=0.6),capprops=dict(lw=0.6),boxprops=dict(lw=0.6))
    for b in bp['boxes']: b.set_facecolor('#d9d9d9')
    axx.plot(range(1,5),[np.mean(d) for d in data],'D',color='#D55E00',ms=3)
    axx.set_xticklabels(SZ); axx.set_xlabel("Grid side $n$"); axx.set_ylabel(yl); axx.grid(alpha=0.25,lw=0.4)
    axx.text(0.02,0.96,t,transform=axx.transAxes,va='top',fontweight='bold')
box(ax[0],[100*(gr.loc[n].ratio-1).values for n in SZ],"(a)","Greedy excess cost (%)")
box(ax[1],[100*(1-th.loc[n].ratio).values for n in SZ],"(b)","Theta* cost saving (%)")
for p in PL:
    m=df[df.planner==p].groupby('n').waypoints.mean(); ax[2].plot(range(4),[m[n] for n in SZ],color=col[p],marker=mk[p],ms=3.2,lw=1,ls=ls[p],label=p)
ax[2].set_yscale('log'); ax[2].set_xticks(range(4)); ax[2].set_xticklabels(SZ); ax[2].set_xlabel("Grid side $n$"); ax[2].set_ylabel("Mean waypoints per path"); ax[2].grid(alpha=0.25,lw=0.4)
ax[2].text(0.02,0.96,"(c)",transform=ax[2].transAxes,va='top',fontweight='bold')
fig.tight_layout(w_pad=1.2); fig.savefig('figs/fig_dist_v5.pdf'); plt.close(fig)
# ---- Fig 4: instance where legacy Theta* crosses racks (n=50) ----
z=np.load('results/grids.npz'); best=None
for i in range(20):
    B=z[f"n50_l{i}"]; P=z[f"pairs_n50_l{i}"]; G=Grid(B)
    for k in range(6):
        s=(int(P[k,0]),int(P[k,1])); g=(int(P[k,2]),int(P[k,3]))
        rl=run_planner("Theta*",G,s,g,los_bresenham); re_=run_planner("Theta*",G,s,g,los_supercover)
        bad=sum(not validator_legal(B,a,b) for a,b in zip(rl['path'],rl['path'][1:]))
        if 2<=bad<=4 and (best is None or bad>best[0]): best=(bad,i,k,B,s,g,rl['path'],re_['path'])
bad,i,k,B,s,g,pl,pe=best; print('fig4 instance',i,k,'bad segs',bad)
fig,a=plt.subplots(figsize=(2.0,2.0)); a.imshow(B,cmap='gray_r',vmin=0,vmax=1.6,interpolation='nearest')
a.plot([p[1] for p in pl],[p[0] for p in pl],'--',color='#D55E00',lw=1.3,label='legacy (collides)')
a.plot([p[1] for p in pe],[p[0] for p in pe],'-',color='#F0E442',lw=1.4,path_effects=None,label='exact supercover')
a.plot(s[1],s[0],'o',color='#009E73',ms=4); a.plot(g[1],g[0],'s',color='#0072B2',ms=4)
a.set_xticks([]); a.set_yticks([]); a.legend(loc='upper center',bbox_to_anchor=(0.5,-0.01),fontsize=6,frameon=False,ncol=2,handlelength=1.8)
fig.savefig('figs/fig_los_v5.pdf',bbox_inches='tight'); plt.close(fig)
