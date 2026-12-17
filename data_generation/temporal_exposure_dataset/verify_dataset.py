import json,sys,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
root=Path(sys.argv[1])
c=json.loads((root.parent.parent/'config.json').read_text())
a=np.load(root/'raw.npy',mmap_mode='r')
W=c['size'];N=len(a)
paths=['short']+[f'long_{n:03}' for n in c['windows']]
tracks={}
for k,p in zip([1]+c['windows'],paths):
    folder=root/p
    rows=[json.loads(r) for r in (folder/'tracks.jsonl').read_text().splitlines()]
    assert len(rows)==N-k+1
    assert int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(folder/'video.mp4')]))==len(rows)
    tracks[p]={r['end']:r for r in rows}
    std=[]
    b=np.zeros(a.shape[1:],float)
    for t in range(N):
        b+=a[t]
        if t>=k:b-=a[t-k]
        if t<k-1:continue
        row=tracks[p][t]
        assert row['start']==t-k+1 and row['video_frame']==t-k+1
        lo,hi=c['display_e']
        test=np.uint8(255*np.clip(((b/k).astype('f')*c['gain_e_dn']-lo)/(hi-lo),0,1)**.69)
        assert np.array_equal(test.squeeze(),np.asarray(Image.open(folder/'images'/f'{t:06}.png')))
        std.append((b[:16]/k).std())
        lines=(folder/'labels'/f'{t:06}.txt').read_text().splitlines()
        assert sum(o['visible'] for o in row['objects'])==len(lines)
        for o in row['objects']:
            if o['visible']:
                line=lines[o['line']].split()
                assert int(line[0])==o['cls'] and np.allclose(np.array(line[1:],float),o['box'])
    print(p,len(rows),min(std),max(std))
if len(paths)==4:
    font=ImageFont.truetype('arial.ttf',19)
    pr=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1040x1112','-r',str(c['fps']),'-i','-','-c:v','libx264','-crf','12','-pix_fmt','yuv420p',str(root/'preview.mp4')],stdin=subprocess.PIPE)
    for t in range(N):
        im=Image.new('RGB',(1040,1112),'#102032')
        d=ImageDraw.Draw(im)
        for j,p in enumerate(paths):
            x=4+j%2*520;y=4+j//2*556
            k=1 if not j else int(p[-3:])
            d.text((x+6,y+4),f'{k*1000/c["fps"]:g} ms     |     Frame {t:03}',font=font,fill='white')
            if t<k-1:
                d.text((x+142,y+250),f'Collecting {t+1} / {k} frames',font=font,fill='#93bbce')
                continue
            view=Image.open(root/p/'images'/f'{t:06}.png').convert('RGB').resize((512,512))
            dr=ImageDraw.Draw(view)
            for o in tracks[p][t]['objects']:
                if not o['visible']:continue
                u,v,w,h=np.array(o['box'])*512
                color='#ffb648' if o['cls'] else '#56ccce'
                dr.rectangle((u-w/2,v-h/2,u+w/2,v+h/2),outline=color)
                if o['cls']:dr.text((u+6,v-16),str(o['id']),fill=color,font=font)
            im.paste(view,(x,y+35))
        pr.stdin.write(im.tobytes())
    pr.stdin.close();assert pr.wait()==0
