"""Standalone sliding-window example. Requires numpy, scipy, pillow, ffmpeg."""
from pathlib import Path
import numpy as np, subprocess
from PIL import Image,ImageDraw,ImageFont
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter
def source(a,p,f,s):
    x,y=p;i,j=np.floor(p).astype(int)
    e=np.arange(-8,10)-.5
    def kernel(dx,dy,w):
        return np.outer(np.diff(ndtr((e+j-y-dy)/w)),np.diff(ndtr((e+i-x-dx)/w)))
    a[j-8:j+9,i-8:i+9]+=f*((1-args.halo)*kernel(0,0,s)+args.halo*kernel(.18,-.1,2.35*s))
def show(a):
    return Image.fromarray(np.uint8(255*np.clip((a.astype('f')*3-28)/156,0,1)**.62))
def encoder(name,w,h,rate):
    return subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',str(rate),'-i','-','-c:v','libx264','-preset','veryfast','-crf','13','-pix_fmt','yuv420p','-movflags','+faststart',str(out/name)],stdin=subprocess.PIPE)
def font(n):return ImageFont.truetype('arial.ttf',n)
import argparse,json
from scipy.ndimage import correlate
from PIL import ImageOps
W,K,N=512,36,250
def light(u,n,seed):
    # Unequal facet weights, projected area and a narrow specular lobe.
    phase=0 if args.mode=="demo" and seed==args.seed else np.random.default_rng(seed+1000000).uniform(-.5,.5)
    th=2*np.pi*((np.asarray(u)-n/2)/args.period+phase)
    mu=np.sin(th)
    f=np.maximum(mu,0)**2+.62*np.maximum(-mu,0)**2
    f+=.18*np.maximum(np.sin(th+.56),0)**2+1.45*np.maximum(np.cos(th+1.21),0)**54
    depth=args.depth if args.mode=="demo" or seed>=900001 else args.depth*[0,.35,.7,1][seed%4]
    return 1-depth+depth*f
def visibility(ob,t,n,long,seed):
    _,p,v,f,s=ob
    u=t+(0 if long else K-1)+(np.arange(6*K if long else 6)+.5)/6
    signal=f*light(u,n,seed).sum()/6
    k=len(u)/6
    area=4*np.pi*s*s*(1+args.halo)**2
    snr=signal/np.sqrt(signal+k*area*(36+4**2))
    return float(snr)
def scene(seed,n):
    rng=np.random.default_rng(seed)
    def vector(length):
        a=rng.uniform(0,2*np.pi)
        return length*np.array([np.cos(a),np.sin(a)])
    drift=vector(args.drift)*K/16
    rel=vector(args.speed)*K/16
    objs=[]
    for j in range(args.stars or rng.integers(5,21)):
        objs.append((0,rng.uniform(28,484,2),drift,10**rng.uniform(2.46,3.85),args.sigma*rng.uniform(.94,1.06)))
    objs.append((1,rng.uniform(135,375,2),drift+rel,args.flux*rng.uniform(.85,1.15),args.sigma))
    sky=gaussian_filter(rng.normal(size=(W,W)),14)
    sky=(36+.65*sky/sky.std()).astype('f')
    raw=np.empty((n,W,W),np.uint16)
    clean=np.empty_like(raw,dtype='f')
    for t in range(n):
        a=sky.copy()
        for cls,p,v,f,s in objs:
            m=6 if cls else 2
            for u in t+(np.arange(m)+.5)/m:
                source(a,p+v*(u-n/2)/K,f/m*(light(u,n,seed) if cls else 1),s)
        clean[t]=a/3
        raw[t]=np.clip(np.rint((rng.poisson(a)+rng.normal(0,4,a.shape))/3),0,4095)
    return raw,clean,objs
def train():
    # Fit a single linear convolution on independent paired exposures.
    X=[];Y=[]
    for seed in range(900001,900007):
        a,_,objs=scene(seed,K)
        s=a[-1].astype(float)-12
        l=a.mean(0)-12
        for cls,p,*_ in objs:
            x,y=p.astype(int)
            X.append(np.lib.stride_tricks.sliding_window_view(s[y-8:y+9,x-8:x+9],(5,5)).reshape(-1,25))
            Y.append(l[y-6:y+7,x-6:x+7].ravel())
    x=np.vstack(X)
    return np.linalg.solve(x.T@x+np.eye(25),x.T@np.concatenate(Y)).reshape(5,5)
def encode(w,c):
    s=w[-1].astype('f');l=w.mean(0,dtype='f')
    ref=np.log(c[0]);events=np.zeros_like(s,dtype=np.int16)
    for a in c[1:]:
        steps=np.trunc((np.log(a)-ref)/args.threshold).astype(np.int16)
        events+=steps
        ref+=args.threshold*steps
    return dict(short=s,long=l,difference=abs(l-s),ratio=(l+1)/(s+1),
        windows=w.reshape(4,K//4,W,W).mean(1,dtype='f'),
        coded=w[np.r_[0:6,24:36]].mean(0,dtype="f"),events=events,
        prediction=np.clip(12+correlate(s-12,kernel),0,4095))
def labels(objs,t,n,long,seed):
    rows=[]
    for cls,p,v,f,s in objs:
        if cls and visibility(objs[-1],t,n,long,seed)<args.min_snr:continue
        xy=(p+.5+v*(t+(K/2 if long else K-.5)-n/2)/K)/W
        wh=(5*s+abs(v)*(1 if long else 1/K))/W
        rows.append(str(cls)+' '+' '.join(f'{z:.8f}' for z in [*xy,*wh]))
    return '\n'.join(rows)+'\n'
def dataset():
    for i in range(args.train+args.val):
        split='train' if i<args.train else 'val'
        seed=args.seed+i
        raw,c,objs=scene(seed,args.frames)
        def path(folder,name):
            d=out/folder/split
            d.mkdir(parents=True,exist_ok=True)
            return d/name
        path('meta',f'{seed}.json').write_text(json.dumps([dict(cls=k,center=p.tolist(),velocity_per_frame=(v/K).tolist(),flux=f,sigma=s) for k,p,v,f,s in objs],indent=2))
        if args.raw:np.save(path('raw',f'{seed}.npy'),raw)
        for t in range(0,len(raw)-K+1,args.stride):
            key=f'{seed}_{t:04}'
            z=encode(raw[t:t+K],c[t:t+K])
            path('visibility',key+'.json').write_text(json.dumps({k:visibility(objs[-1],t,len(raw),b,seed) for b,k in enumerate(['short_snr_proxy','long_snr_proxy'])}))
            for long in (False,True):
                prefix='long_' if long else ''
                show(z['long' if long else 'short']).save(path(prefix+'images',key+'.png'))
                path(prefix+'labels',key+'.txt').write_text(labels(objs,t,len(raw),long,seed))
            if args.encodings:np.savez_compressed(path('encodings',key+'.npz'),**z)
    (out/'data.yaml').write_text(f'path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames: [star, debris]\n',encoding='utf8')
def demo():

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    raw,c,objs=scene(args.seed,N)
    _,p,v,f,s=objs[-1]
    def pos(t):return p+v*(t-N/2)/K
    # Co-aligned cameras, fixed 128 px sensor region. 3 cameras active per frame.
    x,y=np.rint(p).astype(int)
    box=np.s_[y-64:y+64,x-64:x+64]
    rng=np.random.default_rng(144)
    masks=(np.arange(N)[:,None]-np.arange(9))%9<3
    cam=np.zeros((N,9,128,128),np.uint16)
    ev=np.zeros((N,128,128),np.int16)
    for i in range(N):
        a=c[i][box]*3
        cam[i,masks[i]]=np.clip(np.rint((rng.poisson(a,(3,128,128))+rng.normal(0,4,(3,128,128)))/3),0,4095)
        # Time-sampled ideal event model with continuous threshold memory.
        bg=a.copy()
        for u in i+(np.arange(6)+.5)/6:
            source(bg,pos(u)-[x-64,y-64],-f/6*light(u,N,args.seed),s)
        for u in i+(np.arange(6)+.5)/6:
            b=bg.copy()
            source(b,pos(u)-[x-64,y-64],f*light(u,N,args.seed),s)
            log=np.log(np.maximum(b,1))
            if i==0 and u<.1:ref=log.copy()
            count=np.trunc((log-ref)/args.threshold).astype('i2')
            ref+=count*args.threshold
            ev[i]+=count
    np.savez_compressed(out/'sensors.npz',mask=masks,cameras=cam,event_counts=ev,short=raw[:,box[0],box[1]],xy=np.array([pos(i+.5) for i in range(N)]))
    def intensity(a):
        return Image.fromarray(np.uint8(255*np.clip((a.astype('f')*3-30)/118,0,1)**.69))
    def crop(a,i):
        # All panels use a common crop, fixed across the brightness minimum.
        X,Y=np.rint(pos(104+min(0,i-80)+max(0,i-145))-[x-64,y-64]).astype(int)
        return a.crop((X-14,Y-14,X+14,Y+14)).resize((272,272),Image.Resampling.BILINEAR)
    def outputs(i):
        sl=slice(i-K+1,i+1)
        l=raw[sl].mean(0,dtype='f')
        nine=cam[sl].sum((0,1),dtype='f')/(3*K)
        events=ev[sl].sum(0)
        # Ordered RGB channels are a visualization of three successive subwindows.
        thirds=cam[sl].reshape(3,12,9,128,128).sum((1,2),dtype='f')/36
        rgb=Image.merge('RGB',tuple(intensity(a) for a in thirds))
        return [crop(a,i) for a in [intensity(raw[i][box]),intensity(l[box]),intensity(nine),Image.fromarray(np.uint8(255*np.clip(.5+events/14,0,1))),rgb]],l
    titles=['Latest short','Rolling mean','9-camera time RGB','Event sum']
    movie=encoder('live.mp4',1248,846,50)
    stream=encoder('rolling.mp4',512,512,50)
    short=encoder('short.mp4',512,512,50)
    for a in raw:short.stdin.write(intensity(a).convert('RGB').tobytes())
    short.stdin.close();assert short.wait()==0
    flux=light(np.arange(N)+.5,N,args.seed)
    samples={}
    for i in range(K-1,N):
        imgs,l=outputs(i)
        if i in [91,106,117,125,137]:samples[i]=imgs
        stream.stdin.write(intensity(l).convert('RGB').tobytes())
        im=Image.new('RGB',(1248,846),'white')
        d=ImageDraw.Draw(im)
        def label(x,y,msg,n=24,col='#18364a'):
            d.text((x,y),msg,fill=col,font=font(n),anchor='mm')
        label(295,38,'Full field   /   latest 20 ms',29)
        im.paste(intensity(raw[i]),(39,80))
        px,py=pos(i+.5)+[39,80]
        d.ellipse((px-15,py-15,px+15,py+15),outline='#5adacc',width=2)
        for j,a in enumerate([imgs[0],imgs[1],imgs[4],imgs[3]]):
            X=615+310*(j%2);Y=66+335*(j//2)
            label(X+136,Y-30,'('+chr(97+j)+') '+titles[j])
            im.paste(a,(X,Y))
        label(295,616,'Simulated relative brightness',21)
        for xx,txt,col in [(104,'R   Early','#a03128'),(281,'G   Middle','#13713a'),(468,'B   Late','#235fb5')]:label(xx,646,txt,20,col)
        d.line([(40+2*r,755-36*value) for r,value in enumerate(flux)],fill='#158677',width=3)
        d.line((40+2*i,647,40+2*i,758),fill='#c16a26',width=3)
        label(902,721,'36 frames   /   720 ms   /   50 outputs per second',23)
        label(902,765,f'Frames {i-35} to {i}     |     latest frame {i}',23)
        d.line((40,804,1208,804),fill='#cad6dc',width=6)
        d.line((40+1168*(i-35)/N,804,40+1168*(i+1)/N,804),fill='#117d78',width=13)
        movie.stdin.write(im.tobytes())
        if i==125:im.save(out/'frame.png')
    for proc in [movie,stream]:
        proc.stdin.close();assert proc.wait()==0
    plt.rcParams.update({'font.family':'Arial','font.size':8,'pdf.fonttype':42})
    fig,axs=plt.subplots(5,5,figsize=(7.05,6.8))
    fig.subplots_adjust(left=.177,right=.985,top=.882,bottom=.085,hspace=.05,wspace=.05)
    fig.text(.019,.951,'A moving target through a brightness minimum',fontsize=11,weight='bold',color='#193448')
    fig.text(.98,.951,'Fixed crops   /   50 Hz output',ha='right')
    for j,(i,imgs) in enumerate(samples.items()):
        for r,a in enumerate(imgs):
            ax=axs[r,j];ax.axis('off')
            ax.imshow(a,cmap='gray',vmin=0,vmax=255)
            if not r:ax.set_title(f'{(i-125)*20:+d} ms' if i!=125 else '0 ms',pad=5)
            if not j:ax.text(-.09,.5,['(a) Latest short\n20 ms','(b) Rolling mean\n720 ms','(c) Nine cameras\n3 active per slot','(d) Event sum\n720 ms','(e) Time RGB\n9 cameras'][r],transform=ax.transAxes,ha='right',va='center',color='#18364a')
    fig.text(.18,.022,'Time relative to frame 125. White and black indicate net brightening and dimming in (d).',size=7)
        # temporal key
    for xx,txt,col in [(.18,'R   First 240 ms','#a03128'),(.46,'G   Middle 240 ms','#13713a'),(.74,'B   Last 240 ms','#235fb5')]:
        fig.text(xx,.057,txt,color=col,size=7)
    fig.savefig(out/'comparison.pdf')
    fig.savefig(out/'comparison.png',dpi=160)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['demo','dataset'])
    ap.add_argument('--out',type=Path,required=True)
    for name,value in dict(seed=31,stars=0,frames=38,train=1,val=1,stride=1,speed=2.6,drift=.38,flux=940.,sigma=.86,halo=.16,period=96.,depth=.98,min_snr=4.,threshold=.18).items():
        ap.add_argument('--'+name,type=type(value),default=value)
    for name in ['raw','encodings']:ap.add_argument('--'+name,action='store_true')
    args=ap.parse_args()
    if not (0<=args.depth<=1 and args.period>0 and 0<=args.halo<=.5 and args.min_snr>=0 and K<=args.frames<=250 and 0<=args.drift<=2 and 0<=args.speed<=10 and args.threshold>=.01 and args.stride>0 and args.train>0 and args.val>0 and 0<=args.seed<900000-args.train-args.val and args.flux>0 and .45<=args.sigma<=1.6 and args.stars>=0):ap.error('Invalid scene parameters')
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    kernel=train()
    np.save(out/'kernel.npy',kernel)
    (out/'settings.json').write_text(json.dumps(vars(args),default=str,indent=2))
    demo() if args.mode=='demo' else dataset()



