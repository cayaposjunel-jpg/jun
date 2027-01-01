"""A small 3D renderer (OpenGL through moderngl): lit blocks, soft shadows, point
lights, fog, sky, rain, bloom. Runs on a CPU-only machine with Mesa."""
import math
import moderngl
import numpy as np
from PIL import Image

W, H = 1080, 1920

# ---------------- matrices ----------------
def norm(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v

def T(x, y=None, z=None):
    if y is None:
        x, y, z = x
    m = np.eye(4); m[:3, 3] = (x, y, z); return m

def S(x, y=None, z=None):
    if y is None:
        y = z = x
    return np.diag([x, y, z, 1.0])

def Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], float)

def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], float)

def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)

def perspective(fovy, aspect, near=0.2, far=400):
    f = 1 / math.tan(math.radians(fovy) / 2)
    m = np.zeros((4, 4))
    m[0, 0] = f / aspect; m[1, 1] = f
    m[2, 2] = (far + near) / (near - far); m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1
    return m

def ortho(half, near, far):
    m = np.eye(4)
    m[0, 0] = m[1, 1] = 1 / half
    m[2, 2] = -2 / (far - near); m[2, 3] = -(far + near) / (far - near)
    return m

def look_at(eye, target, up=(0, 1, 0)):
    eye = np.asarray(eye, float)
    f = norm(np.asarray(target, float) - eye)
    s = norm(np.cross(f, up)); u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3] = s; m[1, :3] = u; m[2, :3] = -f
    m[0, 3] = -s @ eye; m[1, 3] = -u @ eye; m[2, 3] = f @ eye
    return m

def gl(m):
    return np.asarray(m, "f4").T.tobytes()

# ---------------- meshes (position, normal, uv) ----------------
def _grid(points, normals, uvs, nu, nv, out):
    for j in range(nv - 1):
        for i in range(nu - 1):
            a, b, c, d = j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i
            for k in (a, b, c, a, c, d):
                out.append((*points[k], *normals[k], *uvs[k]))

def rounded_box(sx, sy, sz, r):
    r = min(r, sx / 2, sy / 2, sz / 2)
    half = np.array([sx / 2, sy / 2, sz / 2])
    out = []
    def axis(h):
        if r <= 0:
            return [-h, h]
        steps = [0, 0.3, 0.65, 1.0]
        return [-h + r * s for s in steps] + [h - r * s for s in reversed(steps)]
    for ax, sign in ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)):
        u, v = [(2, 1), (0, 2), (0, 1)][ax]
        us, vs = axis(half[u]), axis(half[v])
        pts, nrm, uvs = [], [], []
        for b in vs:
            for a in us:
                p = np.zeros(3); p[ax] = sign * half[ax]; p[u] = a; p[v] = b
                inner = np.clip(p, -(half - r), half - r)
                n = norm(p - inner) if r > 0 else np.eye(3)[ax] * sign
                pts.append(inner + n * r if r > 0 else p); nrm.append(n)
                uvs.append(((a / half[u] + 1) / 2, (b / half[v] + 1) / 2))
        _grid(pts, nrm, uvs, len(us), len(vs), out)
    return out

def quad():
    pts = [(-.5, -.5, 0), (.5, -.5, 0), (.5, .5, 0), (-.5, .5, 0)]
    uv = [(0, 0), (1, 0), (1, 1), (0, 1)]
    return [(*pts[i], 0, 0, 1, *uv[i]) for i in (0, 1, 2, 0, 2, 3)]

def frustum(top, bottom, sides=12):
    """height 1 centred on y=0; radii at the top and bottom"""
    out = []
    for i in range(sides):
        a0, a1 = 2 * math.pi * i / sides, 2 * math.pi * (i + 1) / sides
        def v(a, y, rad):
            n = norm((math.cos(a), (bottom - top), math.sin(a)))
            return (math.cos(a) * rad, y, math.sin(a) * rad, *n, i / sides, y + .5)
        q = [v(a0, -.5, bottom), v(a1, -.5, bottom), v(a1, .5, top), v(a0, .5, top)]
        out += [q[k] for k in (0, 1, 2, 0, 2, 3)]
        for y, rad, ny in ((.5, top, 1), (-.5, bottom, -1)):
            out += [(0, y, 0, 0, ny, 0, .5, .5), (math.cos(a0) * rad, y, math.sin(a0) * rad, 0, ny, 0, 0, 0),
                    (math.cos(a1) * rad, y, math.sin(a1) * rad, 0, ny, 0, 1, 0)]
    return out

def sphere(n=16):
    pts, uvs = [], []
    for j in range(n + 1):
        th = math.pi * j / n - math.pi / 2
        for i in range(2 * n + 1):
            ph = math.pi * i / n
            pts.append((math.cos(th) * math.cos(ph), math.sin(th), math.cos(th) * math.sin(ph)))
            uvs.append((i / (2 * n), j / n))
    out = []
    _grid(pts, pts, uvs, 2 * n + 1, n + 1, out)
    return out

def leaf():
    """a drooping palm frond of length 1 along +x"""
    out = []
    n = 12
    def p(i, side):
        u = i / n
        w = 0.17 * math.sin(math.pi * min(0.95, u * 0.9 + 0.08)) * (1 if i % 2 else 0.6)
        return (u, 0.35 * u - 0.75 * u * u - abs(side) * w * 0.35, side * w)
    for i in range(n):
        for side in (-1, 1):
            q = [p(i, 0), p(i + 1, 0), p(i + 1, side), p(i, side)]
            nr = norm(np.cross(np.subtract(q[1], q[0]), np.subtract(q[3], q[0])))
            if nr[1] < 0:
                nr = -nr
            out += [(*q[k], *nr, 0, 0) for k in (0, 1, 2, 0, 2, 3)]
    return out

# ---------------- shaders ----------------
VS = """#version 330
uniform mat4 M, VP, LVP; uniform mat3 NM;
in vec3 in_pos; in vec3 in_nrm; in vec2 in_uv;
out vec3 wp; out vec3 nr; out vec2 uv; out vec4 lp;
void main(){ vec4 w = M*vec4(in_pos,1); wp = w.xyz; nr = NM*in_nrm; uv = in_uv; lp = LVP*w; gl_Position = VP*w; }
"""
FS = """#version 330
in vec3 wp; in vec3 nr; in vec2 uv; in vec4 lp; out vec4 frag;
uniform vec3 color; uniform float emis, alpha, uvscale, gloss; uniform int uvmode, hasTex, unlit;
uniform sampler2D tex; uniform sampler2DShadow shadowMap;
uniform vec3 sunDir, sunCol, skyAmb, gndAmb, fogCol, camPos; uniform float fogDen, fogStart;
uniform vec3 plPos[6]; uniform vec3 plCol[6]; uniform float plRad[6]; uniform int npl;
float shadow(){
  vec3 p = lp.xyz/lp.w*0.5+0.5;
  if(p.x<0.||p.x>1.||p.y<0.||p.y>1.||p.z>1.) return 1.0;
  float s = 0.; float px = 1.3/2048.;
  for(int i=-1;i<=1;i++) for(int j=-1;j<=1;j++) s += texture(shadowMap, vec3(p.xy+vec2(i,j)*px, p.z-0.0015));
  return s/9.;
}
void main(){
  vec4 base = vec4(color,1);
  vec3 n = normalize(nr);
  if(hasTex==1){
    vec2 u = uv;
    if(uvmode==2){ vec3 a = abs(n); u = (a.y>a.x && a.y>a.z) ? wp.xz : ((a.x>a.z) ? wp.zy : wp.xy); u *= uvscale; }
    vec4 t = texture(tex,u); base = vec4(t.rgb*color, t.a);
  }
  float al = base.a*alpha; if(al<0.02) discard;
  if(unlit==1){ frag = vec4(base.rgb,al); return; }
  vec3 alb = pow(base.rgb, vec3(2.2));
  vec3 V = normalize(camPos-wp);
  vec3 light = mix(gndAmb, skyAmb, n.y*0.5+0.5);
  float sh = shadow();
  light += sunCol*max(dot(n,sunDir),0.)*sh;
  vec3 spec = vec3(0);
  for(int i=0;i<npl;i++){
    vec3 d = plPos[i]-wp; float dist = length(d); float att = clamp(1.-dist/plRad[i],0.,1.); att*=att;
    vec3 l = d/max(dist,0.001);
    light += plCol[i]*att*max(dot(n,l)*0.75+0.25,0.);
    spec += plCol[i]*att*pow(max(dot(n,normalize(l+V)),0.),60.)*gloss;
  }
  spec += sunCol*pow(max(dot(n,normalize(sunDir+V)),0.),80.)*gloss*sh;
  light += skyAmb*pow(1.-max(dot(n,V),0.),3.)*0.45;
  vec3 col = alb*light + alb*emis + spec;
  col = mix(col, 0.8+(col-0.8)/(1.0+(col-0.8)*5.0), step(0.8,col));
  float f = 1.-exp(-max(length(camPos-wp)-fogStart,0.)*fogDen);
  col = mix(col, pow(fogCol,vec3(2.2)), f*(emis>0.5?0.35:1.0));
  frag = vec4(pow(col,vec3(1./2.2)), al);
}
"""
SHADOW_VS = "#version 330\nuniform mat4 M, LVP; in vec3 in_pos; void main(){ gl_Position = LVP*M*vec4(in_pos,1); }"
SHADOW_FS = "#version 330\nvoid main(){}"
FULL_VS = "#version 330\nin vec2 p; out vec2 v; void main(){ v = p*0.5+0.5; gl_Position = vec4(p,0,1); }"
SKY_FS = """#version 330
in vec2 v; out vec4 frag;
uniform mat4 invVP; uniform vec3 camPos, zen, hor, ground, discDir, discCol; uniform float discSize, stars, time, crescent;
float h(vec3 p){ return fract(sin(dot(p,vec3(127.1,311.7,74.7)))*43758.5453); }
void main(){
  vec4 w = invVP*vec4(v*2.-1.,1,1); vec3 d = normalize(w.xyz/w.w-camPos);
  float t = pow(clamp(d.y*2.2,0.,1.),0.65);
  vec3 c = mix(hor,zen,t);
  if(d.y<0.) c = mix(hor,ground,clamp(-d.y*12.,0.,1.));
  vec3 dd = normalize(discDir); float a = acos(clamp(dot(d,dd),-1.,1.));
  float disc = discSize>0. ? 1.0-smoothstep(discSize*0.92,discSize,a) : 0.;
  if(crescent>0.){ vec3 o = normalize(dd+vec3(discSize*0.55,discSize*0.35,0)); disc *= smoothstep(discSize*0.85,discSize*0.95,acos(clamp(dot(d,o),-1.,1.))); }
  c = mix(c, discCol, disc);
  if(discSize>0.) c += discCol*0.22*exp(-a/(discSize*3.));
  if(stars>0. && d.y>0.02){ vec3 g = floor(d*170.); float s = step(0.9965,h(g)); c += s*stars*(0.6+0.4*sin(time*3.+h(g.yzx)*40.))*vec3(0.9,0.92,1.); }
  frag = vec4(c,1);
}
"""
RAIN_VS = """#version 330
uniform mat4 VP; uniform vec3 center, size, wind, right; uniform float t, speed, len, width;
in vec2 corner; in vec4 seed;
out float a;
void main(){
  float k = 0.75+seed.w*0.5;
  vec3 p = seed.xyz*size;
  p.y -= t*speed*k; p.x += t*wind.x*k; p.z += t*wind.z*k;
  p = mod(p,size) - size*0.5 + center;
  vec3 dir = normalize(vec3(wind.x,-speed,wind.z));
  p += dir*corner.y*len*k + right*corner.x*width;
  a = (1.0-corner.y*0.9)*k;
  gl_Position = VP*vec4(p,1);
}
"""
RAIN_FS = "#version 330\nin float a; out vec4 frag; uniform vec4 col; void main(){ frag = vec4(col.rgb, col.a*a); }"
POST_FS = """#version 330
in vec2 v; out vec4 frag; uniform sampler2D src; uniform float bloom, dim, flash, sat, vig; uniform vec3 tint;
void main(){
  vec3 c = texture(src,v).rgb;
  vec3 b = vec3(0);
  for(int i=-1;i<=1;i++) for(int j=-1;j<=1;j++){
    b += max(textureLod(src, v+vec2(i,j)*vec2(0.008,0.0045), 3.0).rgb-0.84, 0.);
    b += max(textureLod(src, v+vec2(i,j)*vec2(0.022,0.012), 5.0).rgb-0.8, 0.);
  }
  c += b/9.*bloom;
  float g = dot(c,vec3(0.299,0.587,0.114)); c = mix(vec3(g),c,sat)*tint;
  vec2 q = (v-0.5)*vec2(0.9,1.0); c *= 1.0 - vig*smoothstep(0.25,0.75,length(q));
  c = mix(c, vec3(1), flash); c *= 1.0-dim;
  frag = vec4(c,1);
}
"""
OVER_FS = "#version 330\nin vec2 v; out vec4 frag; uniform sampler2D src; uniform float alpha; void main(){ vec4 c = texture(src,v); frag = vec4(c.rgb, c.a*alpha); }"

DEFAULT_ENV = dict(sun_dir=(0.4, 0.8, 0.6), sun_col=(0.92, 0.86, 0.76), sky_amb=(0.46, 0.52, 0.66), gnd_amb=(0.26, 0.21, 0.18),
                   fog_col=(0.75, 0.82, 0.9), fog_den=0.004, fog_start=20, zen=(0.33, 0.6, 0.9), hor=(0.86, 0.9, 0.95),
                   ground=(0.35, 0.45, 0.3), disc_dir=(0.25, 0.3, -1), disc_col=(1.0, 0.95, 0.7), disc_size=0.05, stars=0.0,
                   crescent=0.0, shadow_center=(0, 0, 0), shadow_half=22, bloom=0.28, sat=1.06, vig=0.28, tint=(1, 1, 1))


class Engine:
    def __init__(self, width=W, height=H, samples=4):
        self.w, self.h = width, height
        try:
            ctx = moderngl.create_standalone_context(backend="egl")
        except Exception:
            ctx = moderngl.create_standalone_context()
        self.ctx = ctx
        p = self.prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.shadow_prog = ctx.program(vertex_shader=SHADOW_VS, fragment_shader=SHADOW_FS)
        self.sky = ctx.program(vertex_shader=FULL_VS, fragment_shader=SKY_FS)
        self.rain_prog = ctx.program(vertex_shader=RAIN_VS, fragment_shader=RAIN_FS)
        self.post = ctx.program(vertex_shader=FULL_VS, fragment_shader=POST_FS)
        self.over = ctx.program(vertex_shader=FULL_VS, fragment_shader=OVER_FS)
        full = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
        self.full = {n: ctx.vertex_array(pr, [(full, "2f", "p")]) for n, pr in (("sky", self.sky), ("post", self.post), ("over", self.over))}
        self.msaa = ctx.framebuffer([ctx.renderbuffer((width, height), 4, samples=samples)], ctx.depth_renderbuffer((width, height), samples=samples))
        self.color = ctx.texture((width, height), 4)
        self.color.repeat_x = self.color.repeat_y = False
        self.resolve = ctx.framebuffer([self.color])
        self.final = ctx.framebuffer([ctx.texture((width, height), 3)])
        self.depth = ctx.depth_texture((2048, 2048))
        self.depth.compare_func = "<="
        self.depth.repeat_x = self.depth.repeat_y = False
        self.shadow_fbo = ctx.framebuffer(depth_attachment=self.depth)
        seeds = np.random.default_rng(3).random((2600, 4)).astype("f4")
        corners = np.array([[-.5, 0], [.5, 0], [-.5, 1], [.5, 1]], "f4")
        self.rain_vao = ctx.vertex_array(self.rain_prog, [(ctx.buffer(corners.tobytes()), "2f", "corner"), (ctx.buffer(seeds.tobytes()), "4f/i", "seed")])
        self.meshes, self.textures, self.items = {}, {}, []

    # ---- resources ----
    def mesh(self, key, build):
        m = self.meshes.get(key)
        if m is None:
            buf = self.ctx.buffer(np.array(build(), "f4").tobytes())
            m = (self.ctx.vertex_array(self.prog, [(buf, "3f 3f 2f", "in_pos", "in_nrm", "in_uv")], skip_errors=True),
                 self.ctx.vertex_array(self.shadow_prog, [(buf, "3f 20x", "in_pos")]))
            self.meshes[key] = m
        return m

    def texture(self, key, make, repeat=False, mip=True):
        t = self.textures.get(key)
        if t is None:
            im = make().convert("RGBA").transpose(Image.FLIP_TOP_BOTTOM)
            t = self.ctx.texture(im.size, 4, im.tobytes())
            t.repeat_x = t.repeat_y = repeat
            if mip:
                t.build_mipmaps()
                t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
                t.anisotropy = 4.0
            self.textures[key] = t
        return t

    # ---- draw list ----
    def add(self, mesh, M, color=(255, 255, 255), tex=None, uvmode=1, uvscale=1.0, emis=0.0, alpha=1.0, cast=True, unlit=False, gloss=0.0):
        self.items.append((mesh, M, color, tex, uvmode, uvscale, emis, alpha, cast, unlit, gloss))

    def box(self, M, size, color, r=0.06, **kw):
        sx, sy, sz = (round(float(v), 3) for v in size)
        self.add(self.mesh(("box", sx, sy, sz, r), lambda: rounded_box(sx, sy, sz, r)), M, color, **kw)

    def cube(self, pos, size, color, r=0.06, rot=None, **kw):
        M = T(*pos) if rot is None else T(*pos) @ rot
        self.box(M, size, color, r, **kw)

    def ball(self, pos, radius, color, **kw):
        rx, ry, rz = (radius,) * 3 if np.isscalar(radius) else radius
        self.add(self.mesh("sphere", sphere), T(*pos) @ S(rx, ry, rz), color, **kw)

    def cyl(self, M, top, bottom, color, sides=14, **kw):
        t, b = round(float(top), 3), round(float(bottom), 3)
        self.add(self.mesh(("frustum", t, b, sides), lambda: frustum(t, b, sides)), M, color, **kw)

    def rod(self, a, b, radius, color, sides=8, **kw):
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a; length = np.linalg.norm(d)
        if length < 1e-6:
            return
        y = d / length
        x = norm(np.cross(y, (0, 0, 1) if abs(y[2]) < 0.9 else (1, 0, 0))); z = np.cross(x, y)
        M = np.eye(4); M[:3, 0] = x * radius; M[:3, 1] = y * length; M[:3, 2] = z * radius; M[:3, 3] = (a + b) / 2
        self.cyl(M, 1, 1, color, sides, **kw)

    def quad(self, M, tex=None, color=(255, 255, 255), **kw):
        kw.setdefault("cast", False)
        self.add(self.mesh("quad", quad), M, color, tex, **kw)

    def frond(self, M, color, **kw):
        self.add(self.mesh("leaf", leaf), M, color, **kw)

    # ---- frame ----
    def render(self, cam, env, rain=None, post=None, overlays=()):
        ctx = self.ctx
        e = dict(DEFAULT_ENV); e.update(env)
        eye, target, fov = cam
        P = perspective(fov, self.w / self.h); V = look_at(eye, target)
        VP = P @ V
        sd = norm(e["sun_dir"])
        sc = np.asarray(e["shadow_center"], float)
        half = e["shadow_half"]
        LVP = ortho(half, 1, 140) @ look_at(sc + sd * 60, sc, (0, 0, -1) if abs(sd[1]) > 0.98 else (0, 1, 0))

        self.shadow_fbo.use()
        ctx.clear(depth=1.0)
        ctx.enable_only(moderngl.DEPTH_TEST)
        self.shadow_prog["LVP"].write(gl(LVP))
        for mesh, M, color, tex, uvmode, uvscale, emis, alpha, cast, unlit, gloss in self.items:
            if cast and alpha >= 1 and not unlit:
                self.shadow_prog["M"].write(gl(M))
                mesh[1].render()

        self.msaa.use()
        ctx.clear(0, 0, 0, 1)
        ctx.disable(moderngl.DEPTH_TEST)
        sky = self.sky
        sky["invVP"].write(gl(np.linalg.inv(VP)))
        sky["camPos"].value = tuple(map(float, eye))
        for name, key in (("zen", "zen"), ("hor", "hor"), ("ground", "ground"), ("discDir", "disc_dir"), ("discCol", "disc_col")):
            sky[name].value = tuple(map(float, e[key]))
        sky["discSize"].value = float(e["disc_size"]); sky["stars"].value = float(e["stars"])
        sky["crescent"].value = float(e["crescent"]); sky["time"].value = float(e.get("time", 0))
        self.full["sky"].render(moderngl.TRIANGLE_STRIP)

        ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        p = self.prog
        p["VP"].write(gl(VP)); p["LVP"].write(gl(LVP))
        for name, key in (("sunCol", "sun_col"), ("skyAmb", "sky_amb"), ("gndAmb", "gnd_amb"), ("fogCol", "fog_col")):
            p[name].value = tuple(map(float, e[key]))
        p["sunDir"].value = tuple(map(float, sd))
        p["camPos"].value = tuple(map(float, eye))
        p["fogDen"].value = float(e["fog_den"]); p["fogStart"].value = float(e["fog_start"])
        lights = e.get("lights", [])[:6]
        pos = np.zeros((6, 3), "f4"); col = np.zeros((6, 3), "f4"); rad = np.ones(6, "f4")
        for i, (lp, lc, lr) in enumerate(lights):
            pos[i], col[i], rad[i] = lp, lc, lr
        p["plPos"].write(pos.tobytes()); p["plCol"].write(col.tobytes()); p["plRad"].write(rad.tobytes())
        p["npl"].value = len(lights)
        p["tex"].value = 0; p["shadowMap"].value = 1
        self.depth.use(1)

        def draw(item):
            mesh, M, color, tex, uvmode, uvscale, emis, alpha, cast, unlit, gloss = item
            p["M"].write(gl(M))
            nm = np.linalg.inv(M[:3, :3]).T if abs(np.linalg.det(M[:3, :3])) > 1e-9 else np.eye(3)
            p["NM"].write(np.asarray(nm, "f4").T.tobytes())
            p["color"].value = (color[0] / 255, color[1] / 255, color[2] / 255)
            p["emis"].value = float(emis); p["alpha"].value = float(alpha); p["unlit"].value = int(unlit); p["gloss"].value = float(gloss)
            if tex is None:
                p["hasTex"].value = 0
            else:
                p["hasTex"].value = 1; tex.use(0)
                p["uvmode"].value = uvmode; p["uvscale"].value = float(uvscale)
            mesh[0].render()

        for item in self.items:
            if item[7] >= 1:
                draw(item)
        glass = [i for i in self.items if i[7] < 1]
        glass.sort(key=lambda i: -np.linalg.norm(i[1][:3, 3] - np.asarray(eye)))
        self.msaa.depth_mask = False
        for item in glass:
            draw(item)
        if rain:
            rp = self.rain_prog
            rp["VP"].write(gl(VP))
            f = norm(np.asarray(target, float) - np.asarray(eye, float))
            rp["right"].value = tuple(map(float, norm(np.cross(f, (0, 1, 0)))))
            rp["center"].value = tuple(map(float, rain.get("center", target)))
            rp["size"].value = tuple(map(float, rain.get("size", (30, 24, 24))))
            rp["wind"].value = tuple(map(float, rain.get("wind", (2, 0, 0))))
            for k, d in (("t", 0.0), ("speed", 26.0), ("len", 0.7), ("width", 0.018)):
                rp[k].value = float(rain.get(k, d))
            rp["col"].value = tuple(map(float, rain.get("color", (0.72, 0.8, 0.95, 0.42))))
            self.rain_vao.render(moderngl.TRIANGLE_STRIP, instances=int(rain.get("count", 1200)))
        self.msaa.depth_mask = True

        ctx.copy_framebuffer(self.resolve, self.msaa)
        self.color.build_mipmaps()
        self.color.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.final.use()
        ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
        q = dict(dim=0.0, flash=0.0); q.update(post or {})
        self.color.use(0)
        pp = self.post
        pp["src"].value = 0
        pp["bloom"].value = float(e["bloom"]); pp["sat"].value = float(e["sat"]); pp["vig"].value = float(e["vig"])
        pp["tint"].value = tuple(map(float, e["tint"]))
        pp["dim"].value = float(max(0, min(1, q["dim"]))); pp["flash"].value = float(max(0, min(1, q["flash"])))
        self.full["post"].render(moderngl.TRIANGLE_STRIP)
        if overlays:
            ctx.enable(moderngl.BLEND)
            self.over["src"].value = 0
            for tex, a in overlays:
                tex.use(0)
                self.over["alpha"].value = float(a)
                self.full["over"].render(moderngl.TRIANGLE_STRIP)
        self.items = []
        return self.final.read(components=3)   # rows are bottom-up; ffmpeg flips them
