"""Small cinematic renderer: instanced rounded geometry, soft shadows, DOF, bloom."""
import numpy as np, moderngl, math

W, H = 1080, 1920
SHADOW = 1536

# ---------------- matrices ----------------
def T(x=0, y=0, z=0):
    m = np.eye(4, dtype=np.float32); m[:3, 3] = (x, y, z); return m
def S(x, y=None, z=None):
    y = x if y is None else y; z = x if z is None else z
    return np.diag([x, y, z, 1]).astype(np.float32)
def Rx(a):
    c, s = math.cos(a), math.sin(a); m = np.eye(4, dtype=np.float32); m[1,1]=c; m[1,2]=-s; m[2,1]=s; m[2,2]=c; return m
def Ry(a):
    c, s = math.cos(a), math.sin(a); m = np.eye(4, dtype=np.float32); m[0,0]=c; m[0,2]=s; m[2,0]=-s; m[2,2]=c; return m
def Rz(a):
    c, s = math.cos(a), math.sin(a); m = np.eye(4, dtype=np.float32); m[0,0]=c; m[0,1]=-s; m[1,0]=s; m[1,1]=c; return m

def perspective(fovy, aspect, n, f):
    t = 1/math.tan(fovy/2); m = np.zeros((4,4), np.float32)
    m[0,0]=t/aspect; m[1,1]=t; m[2,2]=(f+n)/(n-f); m[2,3]=2*f*n/(n-f); m[3,2]=-1; return m
def look_at(eye, tgt, roll=0.0):
    eye=np.array(eye,np.float32); tgt=np.array(tgt,np.float32)
    f=tgt-eye; f/=np.linalg.norm(f); up=np.array((math.sin(roll),math.cos(roll),0),np.float32)
    s=np.cross(f,up); s/=np.linalg.norm(s); u=np.cross(s,f)
    m=np.eye(4,dtype=np.float32); m[0,:3]=s; m[1,:3]=u; m[2,:3]=-f; m[:3,3]=-m[:3,:3]@eye; return m
def ortho(r, n, f):
    m=np.eye(4,dtype=np.float32); m[0,0]=1/r; m[1,1]=1/r; m[2,2]=-2/(f-n); m[2,3]=-(f+n)/(f-n); return m

# ---------------- meshes ----------------
def _tris(grid_p, grid_n, flip=False):
    out=[]
    nu, nv = grid_p.shape[0], grid_p.shape[1]
    for i in range(nu-1):
        for j in range(nv-1):
            q=[(i,j),(i+1,j),(i+1,j+1),(i,j),(i+1,j+1),(i,j+1)]
            if flip: q=[q[0],q[2],q[1],q[3],q[5],q[4]]
            for a in q: out.append(np.concatenate([grid_p[a], grid_n[a]]))
    return out

def rbox(sx, sy, sz, r):
    h=np.array((sx/2,sy/2,sz/2)); r=min(r, h.min()*0.999)
    def axis(a):
        v=h[a]
        return np.unique(np.round([-v,-v+r*0.3,-v+r,v-r,v-r*0.3,v],6))
    out=[]
    for a in range(3):
        b,c=(a+1)%3,(a+2)%3
        ub,vc=axis(b),axis(c)
        for sign in (-1,1):
            P=np.zeros((len(ub),len(vc),3)); N=np.zeros_like(P)
            for i,u in enumerate(ub):
                for j,v in enumerate(vc):
                    p=np.zeros(3); p[a]=sign*h[a]; p[b]=u; p[c]=v
                    inner=np.clip(p,-(h-r),h-r); d=p-inner; l=np.linalg.norm(d)
                    n=d/l if l>1e-9 else np.eye(3)[a]*sign
                    P[i,j]=inner+n*r; N[i,j]=n
            out+=_tris(P,N,flip=(sign<0))
    return np.array(out,np.float32)

def sphere(nu=18, nv=12):
    P=np.zeros((nu+1,nv+1,3))
    for i in range(nu+1):
        for j in range(nv+1):
            a=i/nu*2*math.pi; b=(j/nv-0.5)*math.pi
            P[i,j]=(math.cos(b)*math.sin(a), math.sin(b), math.cos(b)*math.cos(a))
    return np.array(_tris(P,P.copy()),np.float32)

def cylinder(r0=1, r1=1, n=18):
    """unit height, base radius r0, top radius r1, centred"""
    out=[]
    P=np.zeros((n+1,2,3)); N=np.zeros_like(P)
    for i in range(n+1):
        a=i/n*2*math.pi; d=np.array((math.sin(a),0,math.cos(a)))
        for j,(y,r) in enumerate(((-0.5,r0),(0.5,r1))):
            P[i,j]=d*r+(0,y,0); k=d+(0,r0-r1,0); N[i,j]=k/np.linalg.norm(k)
    out+=_tris(P,N)
    for y,r,s in ((0.5,r1,1),(-0.5,r0,-1)):
        for i in range(n):
            a,b=i/n*2*math.pi,(i+1)/n*2*math.pi
            tri=[(0,y,0),(r*math.sin(a),y,r*math.cos(a)),(r*math.sin(b),y,r*math.cos(b))]
            if s<0: tri=[tri[0],tri[2],tri[1]]
            for p in tri: out.append(np.array((*p,0,s,0)))
    return np.array(out,np.float32)

def heart(half=0, depth=0.45, n=64):
    """puffy heart, width about 2. half=-1/1 gives one broken side."""
    def pt(t):
        x=16*math.sin(t)**3/16; y=(13*math.cos(t)-5*math.cos(2*t)-2*math.cos(3*t)-math.cos(4*t))/16
        return np.array((x,y+0.15,0))
    if half==0: ts=np.linspace(0,2*math.pi,n+1); ctr=np.array((0,0.05,0.0))
    else:
        ts=np.linspace(0,math.pi,n//2+1)
        if half<0: ts=ts+math.pi
        ctr=np.array((half*0.3,0.05,0.0))
    outline=[pt(t) for t in ts]
    if half:
        a,b=outline[-1],outline[0]
        zig=[]
        for k in range(1,6):
            p=a+(b-a)*k/6; p=p+np.array(((0.12 if k%2 else -0.1),0,0)); zig.append(p)
        outline=outline+zig+[b]
    rings=[(1.0,0.0),(0.92,0.55),(0.72,0.85),(0.4,0.98),(0.0,1.0)]
    out=[]
    for side in (1,-1):
        P=np.array([[ctr+(p-ctr)*s+(0,0,side*depth*z) for s,z in rings] for p in outline])
        for i in range(len(outline)-1):
            for j in range(len(rings)-1):
                q=[P[i,j],P[i+1,j],P[i+1,j+1],P[i,j+1]]
                for tri in ((0,1,2),(0,2,3)):
                    a,b,c=(q[k] for k in tri); nn=np.cross(b-a,c-a); l=np.linalg.norm(nn)
                    if l<1e-9: continue
                    nn/=l
                    if nn[2]*side<0: nn=-nn
                    for v in (a,b,c):
                        sm=(v-ctr)*np.array((0.6,0.6,2.2)); sm=sm/(np.linalg.norm(sm)+1e-9)
                        k=sm*0.65+nn*0.35; out.append(np.concatenate([v,k/np.linalg.norm(k)]))
    return np.array(out,np.float32)

# ---------------- shaders ----------------
SCENE_VS='''#version 330
in vec3 in_pos; in vec3 in_nrm; in mat4 i_model; in vec4 i_col; in vec4 i_par;
uniform mat4 vp, light_vp;
out vec3 v_n, v_w; out vec4 v_col, v_par, v_ls;
void main(){
  vec4 w=i_model*vec4(in_pos,1.0); v_w=w.xyz;
  v_n=transpose(inverse(mat3(i_model)))*in_nrm;
  v_col=i_col; v_par=i_par; v_ls=light_vp*w;
  gl_Position=vp*w;
}'''
SCENE_FS='''#version 330
in vec3 v_n, v_w; in vec4 v_col, v_par, v_ls;
uniform vec3 cam, sun_dir, sun_col, amb_sky, amb_gnd, rim_col, fog_col;
uniform float fog_k, time;
uniform vec4 pl_pos[3]; uniform vec3 pl_col[3];
uniform sampler2DShadow shadow_map;
out vec4 f;
float hash(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float noise(vec2 p){vec2 i=floor(p),q=fract(p);q=q*q*(3.-2.*q);
 return mix(mix(hash(i),hash(i+vec2(1,0)),q.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),q.x),q.y);}
void main(){
  vec3 n=normalize(v_n), V=normalize(cam-v_w);
  vec3 base=pow(v_col.rgb,vec3(2.2));
  int mat=int(v_par.w+0.5);
  if(mat==1){ float k=noise(v_w.xz*0.55)*0.6+noise(v_w.xz*4.0)*0.4; base*=0.72+0.56*k; }
  if(mat==2){ vec2 g=v_w.xz*0.9; g.x+=0.5*mod(floor(g.y),2.0); vec2 q=abs(fract(g)-0.5);
              base*=(max(q.x,q.y)>0.46)?0.62:(0.88+0.24*hash(floor(g))); }
  if(mat==3){ float k=sin(v_w.x*5.0+time*3.0)*sin(v_w.z*4.0-time*2.2); base*=1.0+0.25*k; }
  vec3 p=v_ls.xyz/v_ls.w*0.5+0.5; float sh=1.0;
  if(p.x>0.&&p.x<1.&&p.y>0.&&p.y<1.&&p.z<1.){
    float bias=0.0016+0.003*(1.0-max(dot(n,sun_dir),0.0)); float tx=1.6/1536.0; sh=0.0;
    for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++) sh+=texture(shadow_map,vec3(p.xy+vec2(i,j)*tx,p.z-bias));
    sh/=9.0; }
  float nl=dot(n,sun_dir);
  float diff=max(nl,0.0);
  vec3 amb=mix(amb_gnd,amb_sky,n.y*0.5+0.5);
  float ao=mix(0.62,1.0,clamp(v_w.y*0.55+0.15+n.y,0.0,1.0));
  vec3 c=base*(amb*ao+sun_col*(diff*sh + 0.10*max(0.0,nl*0.5+0.5)));
  vec3 Hh=normalize(sun_dir+V);
  c+=sun_col*pow(max(dot(n,Hh),0.0),48.0)*v_par.y*sh;
  float fr=pow(1.0-max(dot(n,V),0.0),3.0);
  c+=rim_col*fr*v_par.z*(0.45+0.55*base);
  for(int i=0;i<3;i++){ if(pl_pos[i].w<=0.0) continue;
    vec3 L=pl_pos[i].xyz-v_w; float d=length(L); float a=clamp(1.0-d/pl_pos[i].w,0.0,1.0);
    c+=base*pl_col[i]*a*a*max(dot(n,L/d)*0.7+0.3,0.0); }
  c=mix(c, base*(1.0+v_par.x), clamp(v_par.x,0.0,1.0));
  float dist=length(cam-v_w);
  float fg=1.0-exp(-pow(max(dist-9.0,0.0)*fog_k,2.0));
  c=mix(c,fog_col,fg*(1.0-clamp(v_par.x,0.0,0.8)));
  f=vec4(c,dist);
}'''
DEPTH_VS='''#version 330
in vec3 in_pos; in mat4 i_model; uniform mat4 light_vp;
void main(){ gl_Position=light_vp*i_model*vec4(in_pos,1.0); }'''
DEPTH_FS='''#version 330
void main(){}'''
QUAD_VS='''#version 330
in vec2 in_pos; out vec2 uv;
void main(){ uv=in_pos*0.5+0.5; gl_Position=vec4(in_pos,0.0,1.0); }'''
SKY_FS='''#version 330
in vec2 uv; uniform mat4 inv_vp; uniform vec3 cam, top, hor, sun_dir, sun_glow, cloud_col;
uniform float stars, clouds, moon, time; out vec4 f;
float hash(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float noise(vec2 p){vec2 i=floor(p),q=fract(p);q=q*q*(3.-2.*q);
 return mix(mix(hash(i),hash(i+vec2(1,0)),q.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),q.x),q.y);}
void main(){
  vec4 w=inv_vp*vec4(uv*2.0-1.0,1.0,1.0); vec3 d=normalize(w.xyz/w.w-cam);
  vec3 c=mix(hor,top,pow(clamp(d.y*1.7+0.06,0.0,1.0),0.7));
  float s=max(dot(d,sun_dir),0.0);
  c+=sun_glow*(pow(s,10.0)*0.35+pow(s,90.0)*0.8+smoothstep(0.9989,0.9993,s)*3.0*(1.0-moon));
  if(moon>0.5){ float m=smoothstep(0.99435,0.99465,s); float cr=noise(d.xy*55.0)*noise(d.yz*90.0);
     c=mix(c,vec3(1.35,1.32,1.18)*(0.82+0.35*cr),m); }
  if(clouds>0.0 && d.y>-0.02){ vec2 p=d.xz/(d.y+0.22)*1.6+vec2(time*0.02,0.0);
     float k=noise(p)*0.55+noise(p*2.3)*0.3+noise(p*5.1)*0.15;
     c=mix(c,cloud_col,smoothstep(0.52,0.78,k)*clouds); }
  if(stars>0.0){ vec2 g=vec2(atan(d.x,d.z),asin(d.y))*95.0; vec2 id=floor(g); float h=hash(id);
     if(h>0.955){ vec2 o=vec2(hash(id+3.1),hash(id+7.7))*0.6+0.2; float r=length(fract(g)-o);
       c+=vec3(1.0,0.95,0.9)*smoothstep(0.17,0.0,r)*stars*(0.7+0.6*sin(time*3.0+h*90.0)); } }
  f=vec4(c,300.0);
}'''
BB_VS='''#version 330
in vec2 in_pos; in vec4 i_ps; in vec4 i_col; in float i_shape;
uniform mat4 view, proj; out vec2 q; out vec4 col; out float shape;
void main(){ vec4 v=view*vec4(i_ps.xyz,1.0); v.xy+=in_pos*i_ps.w; q=in_pos; col=i_col; shape=i_shape; gl_Position=proj*v; }'''
BB_FS='''#version 330
in vec2 q; in vec4 col; in float shape; out vec4 f;
void main(){ float r=length(q); float a;
  if(shape<0.5) a=pow(max(1.0-r,0.0),2.2);
  else { vec2 k=abs(q); a=max(1.0-(k.x*9.0+k.y),0.0)+max(1.0-(k.y*9.0+k.x),0.0)+pow(max(1.0-r*2.4,0.0),2.0); }
  f=vec4(col.rgb, clamp(a*col.a,0.0,1.0)); }'''
BRIGHT_FS='''#version 330
in vec2 uv; uniform sampler2D src; uniform float thr; out vec4 f;
void main(){ vec2 px=1.0/vec2(textureSize(src,0)); vec3 c=vec3(0);
  for(int i=-1;i<=1;i+=2)for(int j=-1;j<=1;j+=2) c+=texture(src,uv+vec2(i,j)*px).rgb;
  c*=0.25; float l=max(c.r,max(c.g,c.b)); f=vec4(c*max(l-thr,0.0)/max(l,1e-3),1.0); }'''
BLUR_FS='''#version 330
in vec2 uv; uniform sampler2D src; uniform vec2 dir; out vec4 f;
void main(){ vec3 c=texture(src,uv).rgb*0.227;
  float o[3]=float[](1.385,3.231,5.08); float w[3]=float[](0.316,0.07,0.01);
  for(int i=0;i<3;i++){ c+=(texture(src,uv+dir*o[i]).rgb+texture(src,uv-dir*o[i]).rgb)*w[i]; }
  f=vec4(c,1.0); }'''
FINAL_FS='''#version 330
in vec2 uv; uniform sampler2D src, bloom;
uniform float focus, aperture, bloom_k, exposure, sat, vig, flash, fade, iris, zoom, aber;
uniform vec3 tint; out vec4 f;
float coc(float d){ return clamp(abs(d-focus)/max(d,0.1)*aperture, 0.0, d>200.0?3.0:22.0); }
void main(){
  vec2 q=vec2(uv.x,1.0-uv.y); q=(q-0.5)/zoom+0.5;
  vec2 px=1.0/vec2(textureSize(src,0));
  vec4 c0=texture(src,q); float r0=coc(c0.a); vec3 c=c0.rgb;
  if(r0>0.8){ float tw=1.0;
    for(int i=1;i<20;i++){ float a=float(i)*2.39996; float rr=sqrt(float(i)/20.0)*r0;
      vec4 s=texture(src,q+vec2(cos(a),sin(a))*rr*px); float w=(s.a<c0.a)?clamp(coc(s.a)/max(r0,1.0),0.05,1.0):1.0;
      c+=s.rgb*w; tw+=w; } c/=tw; }
  if(aber>0.0){ vec2 d=(q-0.5)*aber; c.r=texture(src,q+d).r; c.b=texture(src,q-d).b; }
  c+=texture(bloom,q).rgb*bloom_k;
  c*=exposure*tint;
  c=clamp((c*(2.51*c+0.03))/(c*(2.43*c+0.59)+0.14),0.0,1.0);
  float l=dot(c,vec3(0.299,0.587,0.114)); c=mix(vec3(l),c,sat);
  c=pow(max(c,0.0),vec3(1.0/2.2));
  vec2 v=uv-0.5; c*=1.0-vig*smoothstep(0.25,0.78,length(v*vec2(1.0,0.95)));
  c=mix(c,vec3(1.0),flash); c*=1.0-fade;
  if(iris<1.5){ float d=length(v*vec2(1.0,1.7778)); c*=smoothstep(iris+0.006,iris,d); }
  f=vec4(c,1.0);
}'''


class Renderer:
    def __init__(self):
        ctx = self.ctx = moderngl.create_standalone_context(backend='egl')
        self.p_scene = ctx.program(vertex_shader=SCENE_VS, fragment_shader=SCENE_FS)
        self.p_depth = ctx.program(vertex_shader=DEPTH_VS, fragment_shader=DEPTH_FS)
        self.p_sky = ctx.program(vertex_shader=QUAD_VS, fragment_shader=SKY_FS)
        self.p_bb = ctx.program(vertex_shader=BB_VS, fragment_shader=BB_FS)
        self.p_br = ctx.program(vertex_shader=QUAD_VS, fragment_shader=BRIGHT_FS)
        self.p_bl = ctx.program(vertex_shader=QUAD_VS, fragment_shader=BLUR_FS)
        self.p_fin = ctx.program(vertex_shader=QUAD_VS, fragment_shader=FINAL_FS)
        quad = ctx.buffer(np.array([-1,-1, 1,-1, -1,1, 1,1], np.float32).tobytes())
        self.q_sky = ctx.vertex_array(self.p_sky, [(quad,'2f','in_pos')])
        self.q_br = ctx.vertex_array(self.p_br, [(quad,'2f','in_pos')])
        self.q_bl = ctx.vertex_array(self.p_bl, [(quad,'2f','in_pos')])
        self.q_fin = ctx.vertex_array(self.p_fin, [(quad,'2f','in_pos')])
        self.bb_buf = ctx.buffer(reserve=6000*36)
        self.q_bb = ctx.vertex_array(self.p_bb, [(quad,'2f','in_pos'), (self.bb_buf,'4f 4f 1f/i','i_ps','i_col','i_shape')])
        self.msaa = ctx.framebuffer(ctx.renderbuffer((W,H),4,samples=4,dtype='f2'), ctx.depth_renderbuffer((W,H),samples=4))
        self.hdr = ctx.texture((W,H),4,dtype='f2'); self.hdr.repeat_x=self.hdr.repeat_y=False
        self.hdr_fbo = ctx.framebuffer(self.hdr)
        def small():
            t=ctx.texture((W//4,H//4),4,dtype='f2'); t.repeat_x=t.repeat_y=False; return t, ctx.framebuffer(t)
        self.b1, self.b1f = small(); self.b2, self.b2f = small()
        self.sh = ctx.depth_texture((SHADOW,SHADOW)); self.sh.compare_func='<='; self.sh.repeat_x=self.sh.repeat_y=False
        self.sh_fbo = ctx.framebuffer(depth_attachment=self.sh)
        self.out = ctx.simple_framebuffer((W,H),3)
        self.meshes = {}

    def mesh(self, key):
        if key not in self.meshes:
            kind=key[0]
            data = (rbox(*key[1:]) if kind=='box' else sphere() if kind=='sph' else
                    cylinder(*key[1:]) if kind=='cyl' else heart(*key[1:]))
            vbo=self.ctx.buffer(data.tobytes()); inst=self.ctx.buffer(reserve=96*4, dynamic=True)
            self.meshes[key]=[vbo, inst, 4, None, None]
        return self.meshes[key]

    def _upload(self, key, arr):
        m=self.mesh(key); n=len(arr)
        if n>m[2] or m[3] is None:
            cap=max(n, m[2]*2 if m[3] is not None else n)
            m[1].release(); m[1]=self.ctx.buffer(reserve=cap*96, dynamic=True); m[2]=cap
            if m[3] is not None: m[3].release(); m[4].release()
            m[3]=self.ctx.vertex_array(self.p_scene,[(m[0],'3f 3f','in_pos','in_nrm'),(m[1],'16f 4f 4f/i','i_model','i_col','i_par')])
            m[4]=self.ctx.vertex_array(self.p_depth,[(m[0],'3f 12x','in_pos'),(m[1],'16f 32x/i','i_model')])
        m[1].write(np.asarray(arr,np.float32).tobytes())
        return m

    def render(self, scene):
        """scene: draws {mesh_key:[24-float rows]}, billboards [9 floats], cam dict, env dict, post dict"""
        ctx=self.ctx; env=scene.env; cam=scene.cam; post=scene.post
        eye=np.array(cam['eye'],np.float32); tgt=np.array(cam['tgt'],np.float32)
        view=look_at(eye,tgt,cam.get('roll',0.0)); proj=perspective(math.radians(cam.get('fov',38)),W/H,0.15,400)
        vp=proj@view
        sun=np.array(env['sun_dir'],np.float32); sun/=np.linalg.norm(sun)
        ctr=np.array(env.get('shadow_ctr',(tgt[0],1.5,tgt[2])),np.float32)
        lvp=ortho(env.get('shadow_r',13.0),1,90)@look_at(ctr+sun*40,ctr)
        mats=[(self._upload(k,v),len(v)) for k,v in scene.draws.items() if v]
        # shadow
        self.sh_fbo.use(); self.sh_fbo.clear(depth=1.0); ctx.enable(moderngl.DEPTH_TEST); ctx.disable(moderngl.BLEND)
        self.p_depth['light_vp'].write(lvp.T.tobytes())
        for m,n in mats: m[4].render(instances=n)
        # main
        self.msaa.use(); self.msaa.clear(0,0,0,300.0, depth=1.0)
        ctx.disable(moderngl.DEPTH_TEST)
        sk=self.p_sky
        sk['inv_vp'].write(np.linalg.inv(vp).T.astype('f4').tobytes()); sk['cam'].value=tuple(eye)
        sdir=np.array(env.get('sky_sun',env['sun_dir']),np.float32); sdir/=np.linalg.norm(sdir)
        for k,v in (('top',env['top']),('hor',env['hor']),('sun_dir',tuple(sdir)),('sun_glow',env['glow']),
                    ('cloud_col',env.get('cloud_col',(1,1,1))),('stars',env.get('stars',0.0)),('clouds',env.get('clouds',0.0)),
                    ('moon',env.get('moon',0.0)),('time',scene.time)):
            if k in sk: sk[k].value=v
        self.q_sky.render(moderngl.TRIANGLE_STRIP)
        ctx.enable(moderngl.DEPTH_TEST)
        ps=self.p_scene
        ps['vp'].write(vp.T.tobytes()); ps['light_vp'].write(lvp.T.tobytes())
        for k,v in (('cam',tuple(eye)),('sun_dir',tuple(sun)),('sun_col',env['sun_col']),('amb_sky',env['amb_sky']),
                    ('amb_gnd',env['amb_gnd']),('rim_col',env['rim']),('fog_col',env['fog']),('fog_k',env.get('fog_k',0.016)),
                    ('time',scene.time)):
            if k in ps: ps[k].value=v
        pl=(scene.lights+[((0,0,0,0),(0,0,0))]*3)[:3]
        ps['pl_pos'].write(np.array([p for p,_ in pl],'f4').tobytes()); ps['pl_col'].write(np.array([c for _,c in pl],'f4').tobytes())
        self.sh.use(0); ps['shadow_map'].value=0
        for m,n in mats: m[3].render(instances=n)
        if scene.bbs:
            bb=np.array(scene.bbs[:6000],np.float32); self.bb_buf.write(bb.tobytes())
            ctx.enable(moderngl.BLEND); ctx.blend_func=(moderngl.SRC_ALPHA,moderngl.ONE,moderngl.ZERO,moderngl.ONE)
            self.msaa.depth_mask=False
            self.p_bb['view'].write(view.T.tobytes()); self.p_bb['proj'].write(proj.T.tobytes())
            self.q_bb.render(moderngl.TRIANGLE_STRIP, instances=len(bb))
            self.msaa.depth_mask=True; ctx.disable(moderngl.BLEND)
        ctx.copy_framebuffer(self.hdr_fbo,self.msaa)
        ctx.disable(moderngl.DEPTH_TEST)
        # bloom
        self.b1f.use(); self.hdr.use(0); self.p_br['src'].value=0; self.p_br['thr'].value=post.get('thr',0.85)
        self.q_br.render(moderngl.TRIANGLE_STRIP)
        for it in (1.0,2.2):
            self.b2f.use(); self.b1.use(0); self.p_bl['src'].value=0; self.p_bl['dir'].value=(it*4/W,0); self.q_bl.render(moderngl.TRIANGLE_STRIP)
            self.b1f.use(); self.b2.use(0); self.p_bl['dir'].value=(0,it*4/H); self.q_bl.render(moderngl.TRIANGLE_STRIP)
        # final
        self.out.use(); self.hdr.use(0); self.b1.use(1)
        pf=self.p_fin; pf['src'].value=0; pf['bloom'].value=1
        focus=cam.get('focus') or float(np.linalg.norm(tgt-eye))
        for k,v in (('focus',focus),('aperture',post.get('aperture',14.0)),('bloom_k',post.get('bloom',0.45)),
                    ('exposure',post.get('exposure',1.0)),('sat',post.get('sat',1.08)),('vig',post.get('vig',0.42)),
                    ('flash',post.get('flash',0.0)),('fade',post.get('fade',0.0)),('iris',post.get('iris',2.0)),
                    ('zoom',post.get('zoom',1.0)),('aber',post.get('aber',0.0)),('tint',post.get('tint',(1,1,1)))):
            if k in pf: pf[k].value=v
        self.q_fin.render(moderngl.TRIANGLE_STRIP)
        return np.frombuffer(self.out.read(components=3,alignment=1),np.uint8).reshape(H,W,3)


class Scene:
    def __init__(self, time=0.0):
        self.draws={}; self.bbs=[]; self.lights=[]; self.cam={}; self.env={}; self.post={}; self.time=time
    def add(self, key, M, col, emis=0.0, spec=0.12, rim=0.35, mat=0):
        row=np.empty(24,np.float32); row[:16]=M.T.ravel(); row[16:19]=col; row[19]=1
        row[20:]=(emis,spec,rim,mat); self.draws.setdefault(key,[]).append(row)
    def box(self, M, size, col, r=0.08, **kw):
        self.add(('box',round(size[0],3),round(size[1],3),round(size[2],3),round(r,3)),M,col,**kw)
    def ball(self, M, rad, col, **kw):
        rx,ry,rz=(rad,rad,rad) if np.isscalar(rad) else rad
        self.add(('sph',),M@S(rx,ry,rz),col,**kw)
    def cyl(self, M, r, h, col, top=1.0, **kw):
        self.add(('cyl',1,round(top,3)),M@S(r,h,r),col,**kw)
    def heart(self, M, s, col, half=0, **kw):
        self.add(('heart',half),M@S(s),col,**kw)
    def glow(self, p, size, col, a=1.0, star=False):
        self.bbs.append((p[0],p[1],p[2],size,col[0],col[1],col[2],a,1.0 if star else 0.0))
