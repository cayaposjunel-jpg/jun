import math, numpy as np
from PIL import Image, ImageDraw
import gl, scenes, main
from gl import T,S,Rx,Ry,Rz
from chars import BOY,GIRL,character,pose

sc=gl.Scene(time=2.2)
scenes.env(sc,'sunset',rim=(1.8,0.6,0.55))
scenes.park(sc,leaf=(0.26,0.46,0.26),cherry=(1.0,0.55,0.66),hill=(0.34,0.32,0.42),gcol=(0.40,0.52,0.26),fountain_on=False)
character(sc,BOY,pose(pos=(-1.12,0,0.5),yaw=0.22,turn=-0.05,tilt=-0.06,eyes='wide',mouth='wavy',brow=-0.9,blush=1.0,tear=1.0,
          hold='rose',arm_r=(0.55,0.02,1.15),arm_l=(0.05,0.12,0.2)))
character(sc,GIRL,pose(pos=(1.12,0,-0.1),yaw=-0.42,turn=0.18,tilt=0.14,eyes='normal',mouth='smile',blush=0.8,
          arm_l=(0.1,0.15,0.2),arm_r=(0.85,0.45,2.2)))
for h in (-1,1):
    sc.heart(T(h*0.13,5.15,-1.3)@Rz(-h*0.2),0.72,(0.95,0.03,0.18),half=h,emis=0.5,spec=1.0,rim=0.9)
sc.glow((0,5.15,-1.9),2.6,(1.0,0.1,0.3),0.45)
scenes.petals(sc,110,0.8,(7,8,4),(1.0,0.45,0.58))
sc.lights.append(((-0.5,4.6,3.2,8.0),(0.55,0.30,0.22)))
scenes.cam(sc,(0.1,4.3,11.6),(0.02,4.3,0),36)
sc.post=dict(aperture=13,bloom=0.6,thr=0.72,sat=1.22,vig=0.55)
R=gl.Renderer(); fr=R.render(sc).copy()
# darken top and bottom so the title reads
g=np.ones((1920,1,1),np.float32)
for y in range(1920):
    top=max(0,1-y/760); bot=max(0,(y-1500)/420)
    g[y]=1-0.55*top-0.45*bot
fr=(fr*g).astype(np.uint8)
def put(text,size,y,fill,stroke=18,angle=0,maxw=1040):
    img=main.text_img(text,size,fill,stroke,maxw)
    main.over(fr,img,540,y,angle=angle)
put('HANGGANG',136,232,(255,255,255),18,3)
put('FRIENDS LANG',112,385,(255,255,255),18,3)
put('BA AKO?',165,562,(255,214,48),22,3)
put('3D LOVE STORY  •  TAGALOG',48,1710,(255,255,255),9)
Image.fromarray(fr).save('cover.png')
Image.fromarray(fr).save('cover.jpg',quality=93)
