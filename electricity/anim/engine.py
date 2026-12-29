"""Tiny voxel renderer: moderngl (headless), sun shadows, water, bloom."""
import numpy as np, moderngl

W, H = 1920, 1080
FLOATS = 14  # pos3 nrm3 col3 ao emis mat lit flow

# ---------------------------------------------------------------- math
def norm(v):
    v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-9)

def perspective(fov, aspect, n, f):
    t = 1 / np.tan(np.radians(fov) / 2)
    return np.array([[t/aspect,0,0,0],[0,t,0,0],[0,0,(f+n)/(n-f),2*f*n/(n-f)],[0,0,-1,0]], float)

def ortho(s, n, f):
    return np.array([[1/s,0,0,0],[0,1/s,0,0],[0,0,-2/(f-n),-(f+n)/(f-n)],[0,0,0,1]], float)

def look_at(eye, tgt, up=(0,1,0)):
    eye = np.asarray(eye, float); f = norm(np.asarray(tgt, float) - eye)
    r = norm(np.cross(f, up)); u = np.cross(r, f)
    m = np.eye(4); m[0,:3], m[1,:3], m[2,:3] = r, u, -f
    m[:3,3] = -m[:3,:3] @ eye
    return m

def translate(x, y, z):
    m = np.eye(4); m[:3,3] = (x, y, z); return m

def rot_y(a):
    c, s = np.cos(a), np.sin(a); m = np.eye(4)
    m[0,0], m[0,2], m[2,0], m[2,2] = c, s, -s, c; return m

def rot_x(a):
    c, s = np.cos(a), np.sin(a); m = np.eye(4)
    m[1,1], m[1,2], m[2,1], m[2,2] = c, -s, s, c; return m

def rot_z(a):
    c, s = np.cos(a), np.sin(a); m = np.eye(4)
    m[0,0], m[0,1], m[1,0], m[1,1] = c, -s, s, c; return m

def scale(s):
    m = np.eye(4); m[0,0] = m[1,1] = m[2,2] = s; return m

# ---------------------------------------------------------------- meshing
def voxel_mesh(grid, palette, size=1.0, origin=(0,0,0), jitter=0.07, seed=3):
    """grid[x,y,z] of material ids -> vertex array with per-corner ambient occlusion."""
    solid = grid > 0
    pad = np.pad(solid, 1)
    colors = np.zeros((256,3), np.float32); emis = np.zeros(256, np.float32); mats = np.zeros(256, np.float32)
    for k, (c, e, m) in palette.items():
        colors[k] = np.array(c, np.float32) / 255; emis[k] = e; mats[k] = m
    rng = np.random.default_rng(seed)
    jit = rng.random(4096).astype(np.float32)
    out = []
    for axis in range(3):
        for sgn in (1, -1):
            d = np.zeros(3, int); d[axis] = sgn
            nb = pad[1+d[0]:pad.shape[0]-1+d[0], 1+d[1]:pad.shape[1]-1+d[1], 1+d[2]:pad.shape[2]-1+d[2]]
            p = np.argwhere(solid & ~nb)
            if axis == 1 and sgn == -1:
                p = p[p[:,1] > 0]
            n = len(p)
            if not n: continue
            u = np.zeros(3, int); v = np.zeros(3, int)
            u[(axis+1) % 3] = 1; v[(axis+2) % 3] = 1
            if sgn < 0: u, v = v, u
            ids = grid[p[:,0], p[:,1], p[:,2]]
            corners = [(-1,-1), (1,-1), (1,1), (-1,1)]
            pos = np.zeros((n,4,3), np.float32); ao = np.zeros((n,4), np.float32)
            base = p + d + 1
            for ci, (su, sv) in enumerate(corners):
                pos[:,ci] = p + 0.5 + 0.5*d + 0.5*su*u + 0.5*sv*v
                s1 = base + su*u; s2 = base + sv*v; c = base + su*u + sv*v
                a = pad[s1[:,0], s1[:,1], s1[:,2]].astype(np.int8)
                b = pad[s2[:,0], s2[:,1], s2[:,2]].astype(np.int8)
                cc = pad[c[:,0], c[:,1], c[:,2]].astype(np.int8)
                ao[:,ci] = np.where((a & b) > 0, 0, 3 - (a + b + cc)) / 3.0
            pos = pos * size + np.array(origin, np.float32)
            h = (p[:,0]*73 + p[:,1]*179 + p[:,2]*283) % 4096
            col = colors[ids] * (1 + (jit[h] - 0.5) * jitter * 2)[:,None]
            flip = (ao[:,0] + ao[:,2]) < (ao[:,1] + ao[:,3])
            order = np.where(flip[:,None], np.array([1,2,3,1,3,0]), np.array([0,1,2,0,2,3]))
            vtx = np.zeros((n,4,FLOATS), np.float32)
            vtx[:,:,0:3] = pos; vtx[:,:,3:6] = d; vtx[:,:,6:9] = col[:,None,:]
            vtx[:,:,9] = ao; vtx[:,:,10] = emis[ids][:,None]; vtx[:,:,11] = mats[ids][:,None]
            vtx[:,:,12] = -1; vtx[:,:,13] = -1
            out.append(np.take_along_axis(vtx, order[:,:,None], 1).reshape(-1, FLOATS))
    return np.concatenate(out) if out else np.zeros((0,FLOATS), np.float32)

class Boxes:
    """Free-form (optionally oriented) boxes for fine detail."""
    FACES = [(0,1),(0,-1),(1,1),(1,-1),(2,1),(2,-1)]
    def __init__(self): self.parts = []
    def add(self, c, size, col, emis=0.0, mat=0.0, lit=-1.0, flow=None, axes=None):
        c = np.asarray(c, np.float32)
        A = np.eye(3, dtype=np.float32) if axes is None else np.asarray(axes, np.float32)
        half = np.asarray(size, np.float32) / 2
        col = np.asarray(col, np.float32) / 255
        vtx = np.zeros((36, FLOATS), np.float32); k = 0
        for ax, s in self.FACES:
            u_i, v_i = (ax+1) % 3, (ax+2) % 3
            if s < 0: u_i, v_i = v_i, u_i
            n = A[ax]*s
            quad = []
            for su, sv in ((-1,-1),(1,-1),(1,1),(-1,1)):
                loc = [0,0,0]; loc[ax] = s; loc[u_i] = su; loc[v_i] = sv
                p = c + A[0]*loc[0]*half[0] + A[1]*loc[1]*half[1] + A[2]*loc[2]*half[2]
                fl = -1.0 if flow is None else flow[0] + (flow[1]-flow[0])*(loc[0]+1)/2
                quad.append((p, fl))
            for i in (0,1,2,0,2,3):
                p, fl = quad[i]
                vtx[k] = (*p, *n, *col, 1.0, emis, mat, lit, fl); k += 1
        self.parts.append(vtx)
    def beam(self, a, b, th, col, emis=0.0, mat=0.0, flow0=None):
        a = np.asarray(a, float); b = np.asarray(b, float)
        x = b - a; L = np.linalg.norm(x); x = x / L
        up = np.array([0,1,0.]) if abs(x[1]) < 0.95 else np.array([1,0,0.])
        z = norm(np.cross(x, up)); y = np.cross(z, x)
        self.add((a+b)/2, (L + th*0.3, th, th), col, emis, mat,
                 flow=None if flow0 is None else (flow0, flow0+L), axes=[x, y, z])
        return L
    def data(self):
        return np.concatenate(self.parts) if self.parts else np.zeros((0,FLOATS), np.float32)

# ---------------------------------------------------------------- shaders
NOISE = """
float hash(vec3 p){ p=fract(p*0.3183099+vec3(0.71,0.113,0.419)); p*=17.0; return fract(p.x*p.y*p.z*(p.x+p.y+p.z)); }
float hash2(vec2 p){ return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453); }
"""
SKYFN = NOISE + """
uniform vec3 uZen, uHor, uSunDir, uDisc, uSunDisc; uniform float uCloud, uStars, uTime;
vec3 skycol(vec3 d, bool detail){
  float h = clamp(d.y,0.0,1.0);
  vec3 c = mix(uHor, uZen, pow(h,0.55));
  float s = max(dot(d,uDisc),0.0);
  c += uSunDisc*(pow(s,900.0)*7.0 + pow(s,40.0)*0.35 + pow(s,5.0)*0.10);
  if(detail && d.y>0.015){
    if(uStars>0.0){ vec3 q=floor(d*260.0); c += vec3(step(0.9972,hash(q)))*uStars*(0.5+hash(q+3.0))*h*2.0; }
    vec2 p = d.xz/(d.y+0.08)*9.0 + vec2(uTime*0.12,0.0);
    vec2 cell=floor(p*1.6);
    float n=0.0, a=0.6; vec2 q=cell/7.0;
    for(int i=0;i<3;i++){ vec2 g=floor(q), f=fract(q); f=f*f*(3.0-2.0*f);
      n += a*mix(mix(hash2(g),hash2(g+vec2(1,0)),f.x), mix(hash2(g+vec2(0,1)),hash2(g+vec2(1,1)),f.x), f.y); q*=2.1; a*=0.5; }
    float cl = smoothstep(0.58,0.66,n)*uCloud*smoothstep(0.015,0.2,d.y);
    vec3 cc = mix(uHor*1.15, vec3(1.0), 0.45) + uSunDisc*0.12;
    cc *= (0.9+0.12*hash2(cell));
    c = mix(c, cc*(uStars>0.3?0.25:1.0), cl);
  }
  return c;
}
"""
COMMON_FS = """
uniform vec3 uSunCol, uAmbSky, uAmbGnd, uFogCol, uCam; uniform float uFog;
uniform vec3 uLPos[10]; uniform vec3 uLCol[10]; uniform float uLRad[10]; uniform int uNL;
uniform sampler2DShadow uShadow;
in vec4 vSh;
float shadow(){
  vec3 p = vSh.xyz/vSh.w*0.5+0.5;
  if(p.x<0.0||p.x>1.0||p.y<0.0||p.y>1.0||p.z>1.0) return 1.0;
  p.z -= 0.0012; float t=1.0/2048.0, s=0.0;
  s+=texture(uShadow,p+vec3(-t,-t,0)); s+=texture(uShadow,p+vec3(t,-t,0));
  s+=texture(uShadow,p+vec3(-t,t,0)); s+=texture(uShadow,p+vec3(t,t,0));
  return s*0.25;
}
vec3 pointlights(vec3 P, vec3 N){
  vec3 L=vec3(0);
  for(int i=0;i<uNL;i++){ vec3 d=uLPos[i]-P; float l=length(d); float a=clamp(1.0-l/uLRad[i],0.0,1.0);
    if(a>0.0) L+=uLCol[i]*a*a*(0.25+0.75*max(dot(N,d/max(l,0.001)),0.0)); }
  return L;
}
vec3 fogged(vec3 c, vec3 P){ float d=length(P-uCam); float f=1.0-exp(-pow(d*uFog,1.7)); return mix(c,uFogCol,clamp(f,0.0,0.96)); }
"""
MAIN_VS = """#version 330
in vec3 in_pos; in vec3 in_nrm; in vec3 in_col; in float in_ao; in float in_emis; in float in_mat; in float in_lit; in float in_flow;
uniform mat4 uVP, uModel, uLightVP;
out vec3 vW; out vec3 vN; out vec3 vL; out vec3 vLN; out vec3 vCol; out float vAo; out float vEmis; flat out int vMat; out float vLit; out float vFlow; out vec4 vSh;
void main(){
  vec4 w=uModel*vec4(in_pos,1.0); vW=w.xyz; vN=normalize(mat3(uModel)*in_nrm); vL=in_pos; vLN=in_nrm;
  vCol=in_col; vAo=in_ao; vEmis=in_emis; vMat=int(in_mat+0.5); vLit=in_lit; vFlow=in_flow;
  vSh=uLightVP*vec4(w.xyz+vN*0.12,1.0); gl_Position=uVP*w;
}
"""
MAIN_FS = """#version 330
""" + NOISE + COMMON_FS + """
uniform vec3 uSunDir; uniform float uCity, uEnergy, uFront, uTime, uTex;
in vec3 vW; in vec3 vN; in vec3 vL; in vec3 vLN; in vec3 vCol; in float vAo; in float vEmis; flat in int vMat; in float vLit; in float vFlow;
out vec4 frag;
void main(){
  vec3 N=normalize(vN);
  vec3 q=floor((vL - vLN*0.02)*uTex);
  float n=hash(q);
  float dist=length(vW-uCam);
  float fade=clamp(1.3-dist*uTex*0.0022,0.0,1.0);
  float amp=0.16; vec3 col=vCol;
  if(vMat==1){ amp=0.26; }                               // grass
  if(vMat==2){ amp=0.09;                                  // concrete panels
     vec3 g=abs(fract(vL/vec3(6.0,4.0,6.0))-0.5); vec3 m=step(vec3(0.482,0.475,0.482),g)*(1.0-abs(vLN));
     col*=1.0-0.16*clamp(m.x+m.y+m.z,0.0,1.0)*fade; }
  if(vMat==3){ amp=0.07; }                                // metal
  if(vMat==4){ amp=0.14; float r=step(0.78,fract(vL.y*2.0)); col*=1.0-0.2*r*fade; }   // roof / brick rows
  if(vMat==5){ amp=0.12; float r=step(0.9,fract((vL.x+vL.z)*1.0)); col*=1.0-0.25*r; }  // planks
  if(vMat==6){ amp=0.05; }                                // snow / smooth
  col*=1.0+(n-0.5)*amp*2.0*fade;
  vec3 alb=pow(max(col,0.0),vec3(2.2));
  float sh=shadow();
  float diff=max(dot(N,uSunDir),0.0)*sh;
  float ao=mix(0.38,1.0,vAo);
  vec3 amb=mix(uAmbGnd,uAmbSky,N.y*0.5+0.5);
  vec3 light=amb*ao + uSunCol*diff*(0.65+0.35*ao) + pointlights(vW,N)*ao;
  vec3 c=alb*light;
  if(vMat==3){ vec3 V=normalize(uCam-vW); float sp=pow(max(dot(reflect(-uSunDir,N),V),0.0),24.0);
     c+=uSunCol*sp*0.35*sh + uAmbSky*pow(1.0-max(dot(N,V),0.0),3.0)*0.5; }
  c+=alb*vEmis*3.2;
  if(vLit>=0.0){
     float on=smoothstep(vLit,vLit+0.015,uCity);
     float fl=0.85+0.3*hash(floor(vW*0.7));
     c=mix(c, pow(vec3(1.0,0.80,0.42),vec3(2.2))*2.6*fl, on);
  }
  if(vFlow>=0.0 && uEnergy>0.0){
     float pulse=smoothstep(0.62,0.98,fract(vFlow*0.11 - uTime*1.7));
     float fr=clamp((uFront-vFlow)/3.0,0.0,1.0);
     c+=vec3(1.0,0.56,0.05)*(0.45+3.6*pulse)*fr*uEnergy;
  }
  frag=vec4(fogged(c,vW),1.0);
}
"""
DEPTH_VS = """#version 330
in vec3 in_pos; uniform mat4 uLightVP, uModel;
void main(){ gl_Position=uLightVP*uModel*vec4(in_pos,1.0); }
"""
DEPTH_FS = "#version 330\nvoid main(){}"
SKY_VS = """#version 330
in vec2 in_p; uniform mat4 uInvVP; out vec4 vFar;
void main(){ gl_Position=vec4(in_p,0.99999,1.0); vFar=uInvVP*vec4(in_p,1.0,1.0); }
"""
SKY_FS = "#version 330\n" + SKYFN + """
uniform vec3 uCam; in vec4 vFar; out vec4 frag;
void main(){ vec3 d=normalize(vFar.xyz/vFar.w-uCam); frag=vec4(skycol(d,true),1.0); }
"""
WATER_VS = """#version 330
in vec3 in_pos; in vec2 in_dir; in float in_kind;
uniform mat4 uVP, uLightVP, uModel; out vec3 vW; out vec2 vDir; flat out int vKind; out vec4 vSh;
void main(){ vec4 w=uModel*vec4(in_pos,1.0); vW=w.xyz; vDir=in_dir; vKind=int(in_kind+0.5); vSh=uLightVP*vec4(w.xyz+vec3(0,0.2,0),1.0); gl_Position=uVP*w; }
"""
WATER_FS = "#version 330\n" + SKYFN + COMMON_FS + """
uniform float uFlowSpeed;
in vec3 vW; in vec2 vDir; flat in int vKind; out vec4 frag;
void main(){
  vec3 V=normalize(uCam-vW); float sh=shadow();
  if(vKind==1){   // falling water
     float a=floor((vW.x)*3.0);
     float v=floor((vW.y + vW.z*0.6)*1.6 + uTime*17.0*(0.8+0.4*hash2(vec2(a,1.0))) + hash2(vec2(a,3.0))*20.0);
     float s=hash2(vec2(a,v*0.5)); float s2=hash2(vec2(a*1.3,floor(v/3.0)));
     vec3 c=mix(vec3(0.07,0.30,0.46), vec3(0.75,0.90,0.97), smoothstep(0.35,1.0,s*0.55+s2*0.55));
     c*=(uAmbSky*1.1+uSunCol*sh*0.6+0.08);
     frag=vec4(fogged(c,vW),0.93); return;
  }
  vec2 p=floor(vW.xz*3.0)/3.0;
  vec2 flow=vDir*uTime*uFlowSpeed;
  vec2 g=vec2(0.0);
  vec2 ks[4]=vec2[](vec2(0.82,0.31),vec2(-0.37,1.13),vec2(1.7,-0.9),vec2(-1.9,-2.3));
  float am[4]=float[](0.055,0.045,0.026,0.017);
  for(int i=0;i<4;i++){ float ph=dot(ks[i],p-flow)+uTime*(1.1+0.35*float(i)); g+=ks[i]*cos(ph)*am[i]; }
  vec3 N=normalize(vec3(-g.x,1.0,-g.y));
  float fres=0.04+0.96*pow(1.0-max(dot(N,V),0.0),4.0);
  vec3 R=reflect(-V,N); R.y=abs(R.y);
  vec3 refl=skycol(R,false);
  float patch_=hash2(floor((p-flow)*1.5));
  vec3 deep=mix(vec3(0.005,0.085,0.17), vec3(0.012,0.15,0.25), patch_);
  vec3 c=mix(deep*(uAmbSky*1.6+uSunCol*sh*0.55+0.05), refl, clamp(fres*0.85,0.0,1.0));
  c+=uSunDisc*pow(max(dot(R,uDisc),0.0),260.0)*7.0*sh;
  if(vKind==2){ float f=hash2(floor((vW.xz-flow*2.0)*2.5)+floor(uTime*9.0)); c=mix(c, vec3(0.7,0.85,0.9)*(uAmbSky+uSunCol*0.5), step(0.62,f)*0.85); }
  else if(vKind==3){ float f=hash2(floor((vW.xz-flow*3.0)*vec2(3.0,0.7))); c=mix(c, vec3(0.35,0.75,1.0), step(0.83,f)*0.8); }
  else { float f=hash2(floor((p-flow*1.3)*3.0)); c+=vec3(0.10,0.22,0.28)*step(0.965,f)*(0.4+sh); }
  c+=pointlights(vW,N)*0.15;
  frag=vec4(fogged(c,vW), 0.90);
}
"""
PART_VS = """#version 330
in vec3 in_pos; in vec3 in_nrm;
in vec3 i_pos; in vec3 i_size; in vec3 i_col; in float i_emis; in float i_alpha; in float i_yaw;
uniform mat4 uVP, uLightVP; out vec3 vW; out vec3 vN; out vec3 vCol; out float vEmis; out float vA; out vec4 vSh;
void main(){
  float c=cos(i_yaw), s=sin(i_yaw); mat3 R=mat3(c,0,-s, 0,1,0, s,0,c);
  vec3 w=R*(in_pos*i_size)+i_pos; vW=w; vN=R*in_nrm; vCol=i_col; vEmis=i_emis; vA=i_alpha;
  vSh=uLightVP*vec4(w+vN*0.12,1.0); gl_Position=uVP*vec4(w,1.0);
}
"""
PART_FS = "#version 330\n" + COMMON_FS + """
uniform vec3 uSunDir; in vec3 vW; in vec3 vN; in vec3 vCol; in float vEmis; in float vA; out vec4 frag;
void main(){
  vec3 N=normalize(vN); vec3 alb=pow(vCol,vec3(2.2));
  float diff=max(dot(N,uSunDir),0.0);
  vec3 face=vec3(1.0)*(0.82+0.18*N.y+0.06*N.x);
  vec3 c=alb*(mix(uAmbGnd,uAmbSky,N.y*0.5+0.5)+uSunCol*diff+pointlights(vW,N))*(1.0-clamp(vEmis,0.0,1.0))
         + alb*face*vEmis*1.5;
  frag=vec4(fogged(c,vW),vA);
}
"""
QUAD_VS = "#version 330\nin vec2 in_p; out vec2 uv; void main(){ uv=in_p*0.5+0.5; gl_Position=vec4(in_p,0,1); }"
BRIGHT_FS = """#version 330
uniform sampler2D uTex0; in vec2 uv; out vec4 frag;
void main(){ vec2 t=1.0/vec2(textureSize(uTex0,0)); vec3 s=vec3(0);
  for(int i=-1;i<=1;i+=2) for(int j=-1;j<=1;j+=2){ vec3 c=texture(uTex0,uv+vec2(i,j)*t).rgb; float l=max(c.r,max(c.g,c.b)); s+=c*max(l-1.05,0.0)/max(l,0.001); }
  frag=vec4(min(s*0.25,vec3(8.0)),1); }
"""
BLUR_FS = """#version 330
uniform sampler2D uTex0; uniform vec2 uDir; in vec2 uv; out vec4 frag;
void main(){ vec2 t=uDir/vec2(textureSize(uTex0,0));
  vec3 c=texture(uTex0,uv).rgb*0.227;
  c+=(texture(uTex0,uv+t*1.385).rgb+texture(uTex0,uv-t*1.385).rgb)*0.316;
  c+=(texture(uTex0,uv+t*3.231).rgb+texture(uTex0,uv-t*3.231).rgb)*0.070;
  frag=vec4(c,1); }
"""
FINAL_FS = """#version 330
uniform sampler2D uScene, uB1, uB2; uniform float uExposure, uBloom, uSat; in vec2 uv; out vec4 frag;
void main(){
  vec2 st=vec2(uv.x,1.0-uv.y);     // flip so that rows come out top-down
  vec3 c=texture(uScene,st).rgb + (texture(uB1,st).rgb*0.75+texture(uB2,st).rgb*0.9)*uBloom;
  c*=uExposure;
  c=clamp((c*(2.51*c+0.03))/(c*(2.43*c+0.59)+0.14),0.0,1.0);
  c=pow(c,vec3(1.0/2.2));
  float l=dot(c,vec3(0.299,0.587,0.114)); c=clamp(mix(vec3(l),c,uSat),0.0,1.0);
  vec2 d=st-0.5; c*=1.0-0.38*pow(dot(d,d)*2.0,1.6);
  frag=vec4(c,1);
}
"""

def cube_vertices():
    b = Boxes(); b.add((0,0,0), (1,1,1), (255,255,255))
    return b.data()[:, :6].copy()

class Renderer:
    def __init__(self, w=W, h=H, scale=1):
        self.w, self.h = w, h
        ctx = self.ctx = moderngl.create_context(standalone=True, backend="egl")
        P = lambda v, f: ctx.program(vertex_shader=v, fragment_shader=f)
        self.main = P(MAIN_VS, MAIN_FS); self.depth = P(DEPTH_VS, DEPTH_FS); self.sky = P(SKY_VS, SKY_FS)
        self.water = P(WATER_VS, WATER_FS); self.part = P(PART_VS, PART_FS)
        self.bright = P(QUAD_VS, BRIGHT_FS); self.blur = P(QUAD_VS, BLUR_FS); self.final = P(QUAD_VS, FINAL_FS)
        quad = ctx.buffer(np.array([-1,-1, 3,-1, -1,3], np.float32).tobytes())
        self.q = {p: ctx.vertex_array(p, [(quad, "2f", "in_p")]) for p in (self.sky, self.bright, self.blur, self.final)}
        col = ctx.renderbuffer((w,h), 4, samples=4, dtype="f2")
        self.ms = ctx.framebuffer([col], ctx.depth_renderbuffer((w,h), samples=4))
        def tex(sz, dtype="f2", c=4):
            t = ctx.texture(sz, c, dtype=dtype); t.repeat_x = t.repeat_y = False
            t.filter = (moderngl.LINEAR, moderngl.LINEAR); return t, ctx.framebuffer([t])
        self.scene_t, self.scene_f = tex((w,h))
        self.b1a = tex((w//(4*scale), h//(4*scale))); self.b1b = tex((w//(4*scale), h//(4*scale)))
        self.b2a = tex((w//(10*scale), h//(10*scale))); self.b2b = tex((w//(10*scale), h//(10*scale)))
        self.out_f = ctx.framebuffer([ctx.renderbuffer((w,h), 4)])
        self.sh_t = ctx.depth_texture((2048,2048)); self.sh_t.compare_func = "<="
        self.sh_t.filter = (moderngl.LINEAR, moderngl.LINEAR); self.sh_t.repeat_x = self.sh_t.repeat_y = False
        self.sh_f = ctx.framebuffer(depth_attachment=self.sh_t)
        self.cube = ctx.buffer(cube_vertices().tobytes())
        self.ibuf = ctx.buffer(reserve=12*4*60000, dynamic=True)
        self.part_vao = ctx.vertex_array(self.part, [(self.cube, "3f 3f", "in_pos", "in_nrm"),
                         (self.ibuf, "3f 3f 3f 1f 1f 1f/i", "i_pos", "i_size", "i_col", "i_emis", "i_alpha", "i_yaw")])
        self.shadow_key = None

    # ---- resources
    def mesh(self, data):
        data = np.ascontiguousarray(data, np.float32)
        vbo = self.ctx.buffer(data.tobytes())
        main = self.ctx.vertex_array(self.main, [(vbo, "3f 3f 3f 1f 1f 1f 1f 1f", "in_pos","in_nrm","in_col","in_ao","in_emis","in_mat","in_lit","in_flow")])
        depth = self.ctx.vertex_array(self.depth, [(vbo, "3f 44x", "in_pos")])
        return (main, depth, len(data))

    def water_mesh(self, data):
        vbo = self.ctx.buffer(np.ascontiguousarray(data, np.float32).tobytes())
        return self.ctx.vertex_array(self.water, [(vbo, "3f 2f 1f", "in_pos", "in_dir", "in_kind")])

    @staticmethod
    def _set(prog, name, val):
        if name not in prog: return
        u = prog[name]
        if isinstance(val, np.ndarray) and val.shape == (4,4):
            u.write(val.T.astype("f4").tobytes())
        elif isinstance(val, np.ndarray):
            u.write(val.astype("f4").tobytes())
        else:
            u.value = val

    # ---- frame
    def render(self, st, fr):
        """st: static set dict, fr: per-frame dict."""
        ctx = self.ctx; env = fr["env"]; I = np.eye(4)
        eye = np.array(fr["eye"], float); tgt = np.array(fr["tgt"], float)
        proj = perspective(fr.get("fov", 50), self.w/self.h, 0.5, 1500)
        VP = proj @ look_at(eye, tgt)
        sun = norm(env["sun_dir"])
        sc = np.array(fr.get("shadow_center", tgt), float); sr = fr.get("shadow_radius", 70)
        texel = sr*2/2048
        sc = np.round(sc/(texel*16))*(texel*16)
        LVP = ortho(sr, 1, 500) @ look_at(sc + sun*220, sc)
        # shadow pass
        self.sh_f.use(); ctx.viewport = (0,0,2048,2048); self.sh_f.clear(depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST); ctx.disable(moderngl.BLEND); ctx.disable(moderngl.CULL_FACE)
        self._set(self.depth, "uLightVP", LVP); self._set(self.depth, "uModel", I)
        for m in st["meshes"]: m[1].render()
        for m, M in fr.get("dyn", []):
            self._set(self.depth, "uModel", M); m[1].render()
        # common uniforms
        L = fr.get("lights", [])[:10]
        lp = np.zeros((10,3)); lc = np.zeros((10,3)); lr = np.ones(10)
        for i, (p, c, r) in enumerate(L): lp[i], lc[i], lr[i] = p, c, r
        common = dict(uVP=VP, uLightVP=LVP, uCam=eye, uSunDir=sun, uSunCol=np.array(env["sun_col"]), uDisc=norm(env.get("disc_dir", env["sun_dir"])),
                      uSunDisc=np.array(env.get("sun_disc", env["sun_col"])), uAmbSky=np.array(env["amb_sky"]),
                      uAmbGnd=np.array(env["amb_gnd"]), uFogCol=np.array(env["fog_col"]), uFog=float(env["fog"]),
                      uZen=np.array(env["zen"]), uHor=np.array(env["hor"]), uCloud=float(env.get("cloud",0)),
                      uStars=float(env.get("stars",0)), uTime=float(fr["time"]), uNL=len(L), uShadow=0,
                      uCity=float(fr.get("city",-1)), uEnergy=float(fr.get("energy",0)), uFront=float(fr.get("front",1e6)),
                      uTex=float(st.get("tex",4.0)), uFlowSpeed=float(fr.get("flow_speed",1.0)))
        for prog in (self.main, self.water, self.part, self.sky):
            for k, v in common.items(): self._set(prog, k, v)
            for k, v in (("uLPos", lp), ("uLCol", lc), ("uLRad", lr)):
                if k in prog: prog[k].write(v.astype("f4").tobytes())
        self._set(self.sky, "uInvVP", np.linalg.inv(VP))
        self.sh_t.use(0)
        self.ms.use(); ctx.viewport = (0,0,self.w,self.h); self.ms.clear(0,0,0,1, depth=1.0)
        ctx.enable(moderngl.CULL_FACE)
        self._set(self.main, "uModel", I)
        for m in st["meshes"]: m[0].render()
        ctx.disable(moderngl.CULL_FACE)
        for m, M in fr.get("dyn", []):
            self._set(self.main, "uModel", M); m[0].render()
        parts = fr.get("parts")
        opaque = trans = None
        if parts is not None and len(parts):
            a = parts[:,10] >= 0.999
            opaque, trans = parts[a], parts[~a]
        if opaque is not None and len(opaque):
            self.ibuf.write(np.ascontiguousarray(opaque, np.float32).tobytes()); self.part_vao.render(instances=len(opaque))
        self.q[self.sky].render(vertices=3)
        ctx.enable(moderngl.BLEND); ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self._set(self.water, "uModel", I)
        for wm in st.get("water", []): wm.render()
        if trans is not None and len(trans):
            d = -np.linalg.norm(trans[:,0:3] - eye, axis=1)
            trans = trans[np.argsort(d)]
            self.ms.depth_mask = False
            self.ibuf.write(np.ascontiguousarray(trans, np.float32).tobytes()); self.part_vao.render(instances=len(trans))
            self.ms.depth_mask = True
        ctx.disable(moderngl.BLEND); ctx.disable(moderngl.DEPTH_TEST)
        ctx.copy_framebuffer(self.scene_f, self.ms)
        # bloom
        def run(prog, src, dst):
            dst[1].use(); ctx.viewport = (0,0,*dst[0].size); src.use(1); self._set(prog, "uTex0", 1); self.q[prog].render(vertices=3)
        run(self.bright, self.scene_t, self.b1a)
        for _ in range(2):
            self._set(self.blur, "uDir", (1.0,0.0)); run(self.blur, self.b1a[0], self.b1b)
            self._set(self.blur, "uDir", (0.0,1.0)); run(self.blur, self.b1b[0], self.b1a)
        self._set(self.blur, "uDir", (1.0,0.0)); run(self.blur, self.b1a[0], self.b2b)
        for _ in range(2):
            self._set(self.blur, "uDir", (0.0,1.0)); run(self.blur, self.b2b[0], self.b2a)
            self._set(self.blur, "uDir", (1.0,0.0)); run(self.blur, self.b2a[0], self.b2b)
        self.out_f.use(); ctx.viewport = (0,0,self.w,self.h)
        self.scene_t.use(1); self.b1a[0].use(2); self.b2b[0].use(3)
        for k, v in (("uScene",1),("uB1",2),("uB2",3),("uExposure",float(env.get("exposure",1.0))),
                     ("uBloom",float(env.get("bloom",0.8))),("uSat",float(env.get("sat",1.12)))):
            self._set(self.final, k, v)
        self.q[self.final].render(vertices=3)
        img = np.frombuffer(self.out_f.read(components=3), np.uint8).reshape(self.h, self.w, 3)
        return img, VP
