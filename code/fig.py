import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=pd.read_csv(sys.argv[1]) if sys.argv[1].endswith('.csv') else pd.read_excel(sys.argv[1])
def maj(r):
    v,c=np.unique(r,return_counts=True); return int(v[c.argmax()]) if c.max()>=2 else 0
parties=['PMLN','PPP','PTI']; names={0:'Neutral',1:'Favour',2:'Against'}
cnt={p:np.bincount([maj(r) for r in d[[p+'a1',p+'a2',p+'a3']].values],minlength=3) for p in parties}
cols=['#257de0','#f47230','#00b894']
plt.rcParams.update({'font.family':'serif','font.size':9})
fig,ax=plt.subplots(figsize=(5.2,2.8))
w=0.26; x=np.arange(3)
for k in range(3):
    vals=[cnt[p][k] for p in parties]
    b=ax.bar(x+(k-1)*(w+0.02),vals,w,color=cols[k],label=names[k],edgecolor='white',linewidth=1)
    for xi,v in zip(x+(k-1)*(w+0.02),vals): ax.text(xi,v+30,str(v),ha='center',va='bottom',fontsize=7.5,color='#191919')
ax.set_xticks(x); ax.set_xticklabels(parties); ax.set_ylabel('Number of tweets',color='#191919')
ax.spines[['top','right']].set_visible(False); ax.spines[['left','bottom']].set_color('#999999')
ax.yaxis.grid(True,color='#e6e6e6',linewidth=0.6); ax.set_axisbelow(True); ax.tick_params(colors='#666666')
ax.set_ylim(0,3300); ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(0.5,1.12))
fig.tight_layout(); fig.savefig(sys.argv[2]); fig.savefig(sys.argv[2].replace('.pdf','.png'),dpi=200)
print(cnt)
