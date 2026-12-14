"""Render all 18 pre-registered examples from the cloud matrix export."""
import csv, hashlib, json, textwrap
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

folder=Path(__file__).resolve().parent
source=(folder/'cloud_alignment.json').read_bytes()
assert hashlib.sha256(source).hexdigest()==json.loads((folder/'verification.json').read_bytes())['alignment_sha256']
data=json.loads(source)
items=data['info']['episodes']
names=['Fixed windows (B0)','LGA (B1)','C (B2)']
mat={k:np.asarray(m) for k,m in data['mat'].items()}
assert len(items)==18 and len(mat)==54
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'text.color':'#152a3c'})
ink='#162f43'
dim='#476478'
cmap=mpl.colors.LinearSegmentedColormap.from_list('alignment',['#f3f7fa','#bce5dc','#53c4b6','#1688a2','#15577e','#172748'])
norm=mpl.colors.Normalize(0,1/3)
(folder/'individual').mkdir(exist_ok=True)
with (folder/'alignment.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.writer(f)
    w.writerow(['order','video','class','episode_pos','query_slot','method','stage_j',*['P_'+str(i)+'j' for i in range(1,8)],'column_mass'])
    for k,item in enumerate(items,1):
        for j in range(3):
            p=mat[f"B{j}_{item['video']}"]
            assert p.shape==(7,3) and np.all(p>=0) and abs(p.sum()-1)<1e-6
            for s,row in enumerate(p.T,1):
                w.writerow([k,item['video'],item['class'],item['episode_pos'],item['query_slot'],f'B{j}',s,*row,row.sum()])

def draw(samples,stem):
    full=len(samples)>1
    rh=0.79 if full else 1.04
    W,H=10.1,1.33+len(samples)*rh
    fig=plt.figure(figsize=(W,H),facecolor='white')
    def txt(x,y,t,size=8,color=ink,**kw):
        fig.text(x/W,1-y/H,t,va='center',fontsize=size,color=color,**kw)
    def rule(y):
        fig.add_artist(Line2D([.16/W,1-.16/W],[1-y/H]*2,transform=fig.transFigure,color='#c6d4dc',lw=.6))
    txt(.16,.22,'SSv2   /   Temporal alignment',13,weight='bold')
    txt(.16,.465,'Rows show stages 1–3. Columns show temporal positions 1–7. Mass is the sum over positions.',8,dim)
    txt(7.19,.2,'$P_{ij}$',10)
    ax=fig.add_axes([7.53/W,1-.245/H,2.39/W,.10/H])
    bar=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),cax=ax,orientation='horizontal',ticks=[0,0.1,0.2,0.3])
    bar.ax.tick_params(labelsize=7,length=2,width=.55,pad=1,colors=dim)
    bar.outline.set_visible(False)
    txt(.16,.79,'Video  /  Ground-truth class',8.6,weight='bold')
    for j,label in enumerate(names):
        x=2.65+2.48*j
        txt(x,.79,label,8.6,weight='bold')
        txt(x+2.05,.79,'Mass',7.6,dim,ha='center')
    rule(.95)
    for idx,(k,item) in enumerate(samples):
        y=idx*rh+.95
        txt(.16,y+.157,f"{k:02}    /    {item['video']}",8.1,'#116c78',weight='bold')
        desc=textwrap.fill(item['class'],width=38)
        txt(.16,y+.31+.059*(len(desc.splitlines())-1),desc,7.45,linespacing=1.1)
        h=rh-.20
        for j in range(3):
            x=2.65+2.48*j
            p=mat[f"B{j}_{item['video']}"].T
            ax=fig.add_axes([x/W,1-(y+rh-.10)/H,1.79/W,h/H])
            ax.pcolormesh(p,edgecolors='white',linewidth=.55,cmap=cmap,norm=norm)
            ax.set_ylim(3,0)
            ax.set_axis_off()
            for s,m in enumerate(p.sum(1)):
                txt(x+2.05,y+.1+h*(s+.5)/3,f'{m:.3f}',7.7,ha='center',family='DejaVu Sans Mono')
        rule(y+rh)
    txt(.16,H-.18,'SSv2 test    /    5-way 1-shot    /    T0    /    Seed 916',7.5,dim)
    txt(9.94,H-.18,'Frozen sample order' if full else 'Frozen sample '+str(samples[0][0])+' of 18',7.5,dim,ha='right')
    if full:
        fig.savefig(folder/(stem+'.pdf'),metadata={'CreationDate':None})
        fig.savefig(folder/(stem+'.png'),dpi=300)
    else:
        fig.savefig(folder/(stem+'.png'),dpi=240)
    plt.close(fig)

draw(list(enumerate(items,1)),'Figure1')
for k,item in enumerate(items,1):
    draw([(k,item)],'individual/fig1_'+item['video'])
