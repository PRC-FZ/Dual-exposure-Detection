"""Reproduce the one-figure example with exposure_simulator.py in the same directory."""
from pathlib import Path
from argparse import Namespace
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Rectangle
from scipy.ndimage import gaussian_filter
import exposure_simulator as sim
out=Path(__file__).resolve().parent.parent/'figures'
out.mkdir(exist_ok=True)
sim.args=Namespace(mode='demo',seed=31,stars=0,speed=2.6,drift=.38,flux=940.,sigma=.86,halo=.16,period=96.,depth=.98,threshold=.18)
sim.kernel=sim.train()
raw,clean,objs=sim.scene(31,250)
t=60
z=sim.encode(raw[t:t+36],clean[t:t+36])
o=objs[-1]
x,y=np.rint(o[1]+o[2]*(t+18-125)/36).astype(int)
def intensity(a):return np.clip((3*a-29)/125,0,1)**.68
def blur(a):return gaussian_filter(a,.72)
s,l=blur(z['short']),blur(z['long'])
r=np.log2((l+1)/(s+1))*np.clip((np.maximum(l,s)-15)/5,0,1)
u=np.clip(r/.38,-1,1)[...,None];ratio=np.clip([.05,.085,.12]+np.maximum(-u,0)*[.16,.7,.88]+np.maximum(u,0)*[.95,.62,.1],0,1)
panels=[intensity(z['short']),intensity(z['long']),np.clip((blur(z['difference'])-2.4)/13,0,1),ratio,None,intensity(z['coded']),np.clip(.5+z['events']/14,0,1),intensity(z['prediction'])]
plt.rcParams.update({'font.family':'Arial','font.size':7.4,'pdf.fonttype':42})
fig=plt.figure(figsize=(7.05,4.53))
titles=['Short exposure','Long exposure','Difference','Ratio','Four exposures','Coded shutter','Events','Prediction']
subs=['Latest 20 ms','720 ms mean',r'$|L-S|$','Blue: S > L    Gold: L > S','4 successive 180 ms means','On 6 / off 18 / on 12','Net polarity','Estimated L from S']
def panel(a,left,bot,w,small=False):
    h=w*7.05/4.53
    ax=fig.add_axes([left,bot,w,h])
    ax.imshow(a,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
    ax.axis('off')
    ax.add_patch(Circle((x,y),24,fill=False,ec='#36b8cb',lw=.65,ls='--'))
    iw=w*(.49 if small else .42)
    ih=iw*7.05/4.53
    ia=fig.add_axes([left+w-iw-.001,bot+h-ih-.001,iw,ih])
    ia.imshow(a[y-10:y+11,x-10:x+11],cmap='gray',vmin=0,vmax=1,interpolation='bilinear')
    ia.set_xticks([]);ia.set_yticks([])
    for sp in ia.spines.values():sp.set_color('#32a7bb');sp.set_linewidth(.48)
for j,a in enumerate(panels):
    left=.012+.247*(j%4);bot=.548-(j//4)*.447
    fig.text(left+.1175,bot+.414,'('+chr(97+j)+')  '+titles[j],ha='center',weight='bold',color='#182f44',fontsize=8)
    fig.text(left+.1175,bot+.378,subs[j],ha='center',fontsize=6.7,color='#385268')
    if j==4:
        for i,b in enumerate(z['windows']):panel(intensity(b),left+i%2*.1185,bot+(1-i//2)*.1185*7.05/4.53,.1165,True)
    else:panel(a,left,bot,.235)
fig.text(.013,.038,'50 fps',weight='bold',color='#17354a')
fig.text(.986,.038,'20 ms step',ha='right',color='#17354a')
for i in [0,12,48]:
    fig.add_artist(Rectangle((.09+i*.0133,.038),(.4788 if i==12 else .1596),.014,transform=fig.transFigure,fc='#167e87' if 12<=i<48 else '#d6e1e6',lw=0))
fig.text(.489,.009,'36-frame sliding window',ha='center',color='#15636b',size=7)
for ext,dpi in [('pdf',600),('png',400)]:fig.savefig(out/('fig_encoding_design.'+ext),dpi=dpi)
fig.savefig(out/'fig_encoding_design_preview.png',dpi=160)

