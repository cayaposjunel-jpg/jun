import sys, os, subprocess, math, json, time
import numpy as np, soundfile as sf
from PIL import Image, ImageDraw, ImageFont
import gl, scenes
from lines import L

FPS=24; DUR=60.0; W,H=gl.W,gl.H
# voice start times (seconds). Narrator: n*, boy: b*, girl: g*
VO={'n1':0.10,'n2a':2.75,'n2b':6.50,'n3a':9.35,'n3b':12.45,'n4':16.25,'gig':18.75,'b4':20.15,
    'n5a':23.45,'n5b':26.55,'n6':31.30,'b6':35.45,'n7':40.25,'g7':45.02,'b8a':47.45,'b8b':50.20,
    'n9':54.75,'b9':57.75}
SPEED={'n1':1.14,'n9':1.05}   # tighten lines that must fit their scene
def wav(k): return sf.read(f'v_{k}.wav',dtype='float32')[0]

def font(sz,w='Bold'):
    return ImageFont.truetype(f'/usr/share/fonts/truetype/google-fonts/Poppins-{w}.ttf',sz)

def text_img(text,sz,fill=(255,255,255),stroke=10,maxw=940,shadow=True,spacing=4):
    f=font(sz); words=text.split(); lines=[]; cur=''
    d=ImageDraw.Draw(Image.new('RGBA',(1,1)))
    for w in words:
        t=(cur+' '+w).strip()
        if d.textlength(t,font=f)>maxw and cur: lines.append(cur); cur=w
        else: cur=t
    lines.append(cur)
    lh=int(sz*1.18)+spacing
    img=Image.new('RGBA',(W,lh*len(lines)+stroke*2+30),(0,0,0,0)); d=ImageDraw.Draw(img)
    for i,l in enumerate(lines):
        x=W/2; y=stroke+i*lh+lh/2
        if shadow: d.text((x+5,y+9),l,font=f,fill=(0,0,0,150),stroke_width=stroke,stroke_fill=(0,0,0,150),anchor='mm')
        d.text((x,y),l,font=f,fill=fill+(255,),stroke_width=stroke,stroke_fill=(0,0,0,255),anchor='mm')
    return img

def chunks(text,n=4):
    """split a subtitle into short phrases at punctuation, max n words"""
    words=text.split(); out=[]; cur=[]
    for i,w in enumerate(words):
        cur.append(w)
        rest=len(words)-i-1
        if (w[-1] in '.!?…,' and len(cur)>=2 and rest!=1) or (len(cur)>=n and rest!=1) or rest==0:
            out.append(' '.join(cur)); cur=[]
    return out

SUBS=[]  # (start,end,img)
WORDS=json.load(open('words.json'))
for k,st in VO.items():
    if k in ('gig','g7'): continue
    dur=len(wav(k))/24000; txt=L[k][1]; ch=chunks(txt); w=WORDS.get(k,[])
    exact=len(w)==len(txt.split())
    weight=[sum(c in 'aeiouAEIOU' for c in x)+1.0*x.count('…')+0.6*x.count(',')+0.5 for x in ch]
    s=st; i=0
    for c,wt in zip(ch,weight):
        n=len(c.split())
        if exact: s,e=st+w[i][1],st+w[i+n-1][2]
        else: e=s+dur*wt/sum(weight)
        i+=n
        big = k in ('n1','b9')
        SUBS.append([s,e,text_img(c, 84 if big else 66, (255,255,255), 12 if big else 9), k])
        s=e
    print(k,'word-timed' if exact else 'estimated')
for i in range(len(SUBS)-1):
    gap=SUBS[i+1][0]-SUBS[i][1]
    SUBS[i][1]=SUBS[i][1]+min(max(gap,0),0.35)
SUBS[-1][1]=min(SUBS[-1][1]+0.3,59.95)

# lip-sync envelopes
N=int(DUR*FPS)+1
TALK={'boy':np.zeros(N),'girl':np.zeros(N)}
for k,st in VO.items():
    who='boy' if k[0]=='b' else ('girl' if k in ('g7','gig') else None)
    if not who: continue
    a=wav(k); step=24000//FPS
    for i in range(len(a)//step):
        f=int(st*FPS)+i
        if f<N: TALK[who][f]=min(1.0,float(np.sqrt(np.mean(a[i*step:(i+1)*step]**2)))*7.0)

def over(frame,img,cx,cy,scale=1.0,alpha=1.0,angle=0.0):
    if scale!=1.0: img=img.resize((max(1,int(img.width*scale)),max(1,int(img.height*scale))),Image.BICUBIC)
    if angle: img=img.rotate(angle,Image.BICUBIC,expand=True)
    x=int(cx-img.width/2); y=int(cy-img.height/2)
    x0,y0=max(x,0),max(y,0); x1,y1=min(x+img.width,W),min(y+img.height,H)
    if x1<=x0 or y1<=y0: return
    a=np.asarray(img)[y0-y:y1-y,x0-x:x1-x].astype(np.float32)
    al=a[...,3:4]/255.0*alpha
    reg=frame[y0:y1,x0:x1].astype(np.float32)
    frame[y0:y1,x0:x1]=(reg*(1-al)+a[...,:3]*al+0.5).astype(np.uint8)

POPS={ # big comic words: (start,end,img,x,y,angle)
 'bro':(20.15,21.2,text_img('BROOO!',170,(255,222,60),16),540,470,7),
 'oo':(45.02,46.6,text_img('OO!!! ❤',10,(255,255,255),1),540,430,0),
 'robux':(57.95,59.25,text_img('WALLET: 0',140,(255,70,80),16),540,300,-6),
}
POPS['oo']=(45.02,46.7,text_img('OO!!!',260,(255,90,140),20),540,430,-5)

def overlays(frame,t):
    for k,(a,b,img,x,y,ang) in POPS.items():
        if a<=t<b:
            u=(t-a)/0.22
            over(frame,img,x,y,max(0.05,scenes.outback(min(u,1))),1.0-scenes.ramp(t,b-0.2,b),ang)
    for s,e,img,k in SUBS:
        if s<=t<e:
            u=min((t-s)/0.14,1.0)
            over(frame,img,540,1500,0.82+0.18*scenes.outback(u),min(1.0,u*2))
            break

def talk_at(f): return {k:float(v[min(f,N-1)]) for k,v in TALK.items()}

COVER=None
def render_frame(R,f):
    global COVER
    t=f/FPS
    if f<4 and os.path.exists('cover.png'):
        if COVER is None: COVER=np.asarray(Image.open('cover.png').convert('RGB'))
        return COVER
    sc=scenes.build(t,talk_at(f))
    frame=R.render(sc).copy()
    overlays(frame,t)
    return frame

if __name__=='__main__':
    R=gl.Renderer()
    if sys.argv[1]=='stills':
        ts=[float(x) for x in sys.argv[2].split(',')]
        ims=[]
        for t in ts:
            t0=time.time(); fr=render_frame(R,int(round(t*FPS))); dt=time.time()-t0
            im=Image.fromarray(fr).resize((360,640),Image.LANCZOS)
            ImageDraw.Draw(im).text((8,8),f'{t:.2f}s {dt:.2f}',fill=(255,255,0),font=font(20,'Bold'))
            ims.append(im)
        cols=6; rows=(len(ims)+cols-1)//cols
        sheet=Image.new('RGB',(360*cols,640*rows))
        for i,im in enumerate(ims): sheet.paste(im,((i%cols)*360,(i//cols)*640))
        sheet.save(sys.argv[3],quality=90)
    else:
        a,b=int(sys.argv[2]),int(sys.argv[3])
        ff=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-',
             '-c:v','libx264','-preset','medium','-crf','19','-pix_fmt','yuv420p','-threads','1',sys.argv[4]],stdin=subprocess.PIPE)
        t0=time.time()
        for f in range(a,b):
            ff.stdin.write(render_frame(R,f).tobytes())
            if (f-a)%48==0: print(f,round((time.time()-t0)/(f-a+1),3),flush=True)
        ff.stdin.close(); ff.wait(); print('DONE',flush=True)
