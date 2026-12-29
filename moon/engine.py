"""Small software voxel renderer (numpy + numba).

The picture is ray-marched at 360x640 with real voxel geometry, per-voxel ambient
occlusion, sun shadows and HDR bloom, then scaled 3x with nearest-neighbour so it
keeps a crisp pixel-art look.
"""
import math

import numpy as np
from numba import njit, prange
from scipy import ndimage

W, H = 360, 640
N = W * H


# ------------------------------------------------------------------ materials
def lin(hexcode):
    """'#rrggbb' -> linear-light float32 colour."""
    h = hexcode.lstrip("#")
    return (np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0) ** 2.2


ALBEDO = np.zeros((256, 3), np.float32)
EMIT = np.zeros(256, np.float32)
NIGHT = np.zeros(256, np.float32)  # emissive only where the sun does not reach
JITTER = np.zeros(256, np.float32)
_materials = {}


def M(hexcode, emit=0.0, night=0.0, jitter=0.09):
    """Material id for a colour (created on first use)."""
    key = (hexcode, emit, night, jitter)
    if key not in _materials:
        i = len(_materials) + 1
        if i > 255:
            raise RuntimeError("too many materials")
        _materials[key] = i
        ALBEDO[i], EMIT[i], NIGHT[i], JITTER[i] = lin(hexcode), emit, night, jitter
    return _materials[key]


# ------------------------------------------------------------------ objects
def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float64)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float64)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float64)


def bricks(grid):
    """Coarse 8x8x8 occupancy used to skip empty space."""
    nx, ny, nz = grid.shape
    px, py, pz = (-nx) % 8, (-ny) % 8, (-nz) % 8
    g = np.pad(grid, ((0, px), (0, py), (0, pz)))
    g = g.reshape(g.shape[0] // 8, 8, g.shape[1] // 8, 8, g.shape[2] // 8, 8)
    return (g.max(axis=(1, 3, 5)) > 0).astype(np.uint8)


_brick_cache = {}


def cached_bricks(grid):
    """bricks() for the large static models, which are reused every frame."""
    if grid.size < 200_000:
        return bricks(grid)
    key = id(grid)
    if key not in _brick_cache:
        _brick_cache[key] = (grid, bricks(grid))  # keeps `grid` alive, so the id stays unique
    return _brick_cache[key][1]


class Obj:
    """A voxel grid placed in the world. `pivot` is in voxel units."""

    def __init__(self, grid, pos=(0, 0, 0), scale=1.0, rot=None, pivot=None, shadows=True,
                 ao=1.0):
        self.grid = grid
        self.brick = cached_bricks(grid)
        self.ao = ao  # strength of the ambient occlusion, lower for planets
        self.pos = np.array(pos, np.float64)
        self.scale = float(scale)
        self.rot = np.eye(3) if rot is None else rot
        self.pivot = np.array(grid.shape, np.float64) / 2 if pivot is None else np.array(pivot, np.float64)
        self.shadows = shadows

    def to_local(self, p):
        return (p - self.pos) @ self.rot / self.scale + self.pivot

    def to_world(self, p):
        return (p - self.pivot) * self.scale @ self.rot.T + self.pos


# ------------------------------------------------------------------ camera
class Camera:
    def __init__(self, pos, target, fov=55.0, roll=0.0, up=(0, 1, 0)):
        self.pos = np.array(pos, np.float64)
        f = np.array(target, np.float64) - self.pos
        f /= np.linalg.norm(f)
        r = np.cross(f, np.array(up, np.float64))
        if np.linalg.norm(r) < 1e-6:
            r = np.cross(f, np.array((0.0, 0.0, -1.0)))
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        if roll:
            c, s = math.cos(roll), math.sin(roll)
            r, u = r * c + u * s, u * c - r * s
        self.f, self.r, self.u = f, r, u
        self.ty = math.tan(math.radians(fov) / 2)
        self.tx = self.ty * W / H

    def rays(self):
        x = ((np.arange(W) + 0.5) / W * 2 - 1) * self.tx
        y = (1 - (np.arange(H) + 0.5) / H * 2) * self.ty
        d = self.f[None, None, :] + x[None, :, None] * self.r + y[:, None, None] * self.u
        d /= np.linalg.norm(d, axis=2, keepdims=True)
        return d.reshape(N, 3)

    def project(self, p):
        """World points (n,3) -> screen x, y, distance, in-front flag."""
        v = np.atleast_2d(p) - self.pos
        z = v @ self.f
        ok = z > 1e-3
        zz = np.where(ok, z, 1.0)
        x = ((v @ self.r) / zz / self.tx + 1) / 2 * W
        y = (1 - (v @ self.u) / zz / self.ty) / 2 * H
        return x, y, np.linalg.norm(v, axis=1), ok


# ------------------------------------------------------------------ kernels
@njit(cache=True, fastmath=False)
def _march(grid, brick, ox, oy, oz, dx, dy, dz, tlimit):
    """DDA through one grid. Returns (t, ix, iy, iz, axis); t < 0 means no hit."""
    nx, ny, nz = grid.shape
    if abs(dx) < 1e-9:
        dx = 1e-9
    if abs(dy) < 1e-9:
        dy = 1e-9
    if abs(dz) < 1e-9:
        dz = 1e-9
    ax0, ax1 = (0.0 - ox) / dx, (nx - ox) / dx
    ay0, ay1 = (0.0 - oy) / dy, (ny - oy) / dy
    az0, az1 = (0.0 - oz) / dz, (nz - oz) / dz
    nxt, nyt, nzt = min(ax0, ax1), min(ay0, ay1), min(az0, az1)
    tin = max(nxt, nyt, nzt)
    tout = min(max(ax0, ax1), max(ay0, ay1), max(az0, az1))
    if tout < max(tin, 0.0) or tin > tlimit:
        return -1.0, 0, 0, 0, 0
    axis = 0 if (nxt >= nyt and nxt >= nzt) else (1 if nyt >= nzt else 2)
    t = max(tin, 0.0)
    sx = 1 if dx > 0 else -1
    sy = 1 if dy > 0 else -1
    sz = 1 if dz > 0 else -1
    idx, idy, idz = abs(1.0 / dx), abs(1.0 / dy), abs(1.0 / dz)
    eps = 1e-5 / max(abs(dx), abs(dy), abs(dz))
    ix = min(max(int(math.floor(ox + dx * (t + eps))), 0), nx - 1)
    iy = min(max(int(math.floor(oy + dy * (t + eps))), 0), ny - 1)
    iz = min(max(int(math.floor(oz + dz * (t + eps))), 0), nz - 1)
    tx = (ix + (1 if dx > 0 else 0) - ox) / dx
    ty = (iy + (1 if dy > 0 else 0) - oy) / dy
    tz = (iz + (1 if dz > 0 else 0) - oz) / dz
    for _ in range(2000):
        if grid[ix, iy, iz] != 0:
            return t, ix, iy, iz, axis
        if brick[ix >> 3, iy >> 3, iz >> 3] == 0:
            ex = (((ix >> 3) + (1 if dx > 0 else 0)) * 8 - ox) / dx
            ey = (((iy >> 3) + (1 if dy > 0 else 0)) * 8 - oy) / dy
            ez = (((iz >> 3) + (1 if dz > 0 else 0)) * 8 - oz) / dz
            if ex <= ey and ex <= ez:
                t, axis = ex, 0
                ix = ((ix >> 3) + 1) * 8 if sx > 0 else (ix >> 3) * 8 - 1
                iy = min(max(int(math.floor(oy + dy * t)), 0), ny - 1)
                iz = min(max(int(math.floor(oz + dz * t)), 0), nz - 1)
            elif ey <= ez:
                t, axis = ey, 1
                iy = ((iy >> 3) + 1) * 8 if sy > 0 else (iy >> 3) * 8 - 1
                ix = min(max(int(math.floor(ox + dx * t)), 0), nx - 1)
                iz = min(max(int(math.floor(oz + dz * t)), 0), nz - 1)
            else:
                t, axis = ez, 2
                iz = ((iz >> 3) + 1) * 8 if sz > 0 else (iz >> 3) * 8 - 1
                ix = min(max(int(math.floor(ox + dx * t)), 0), nx - 1)
                iy = min(max(int(math.floor(oy + dy * t)), 0), ny - 1)
            if ix < 0 or iy < 0 or iz < 0 or ix >= nx or iy >= ny or iz >= nz or t > tlimit:
                break
            tx = (ix + (1 if dx > 0 else 0) - ox) / dx
            ty = (iy + (1 if dy > 0 else 0) - oy) / dy
            tz = (iz + (1 if dz > 0 else 0) - oz) / dz
            continue
        if tx <= ty and tx <= tz:
            t, axis = tx, 0
            ix += sx
            tx += idx
            if ix < 0 or ix >= nx:
                break
        elif ty <= tz:
            t, axis = ty, 1
            iy += sy
            ty += idy
            if iy < 0 or iy >= ny:
                break
        else:
            t, axis = tz, 2
            iz += sz
            tz += idz
            if iz < 0 or iz >= nz:
                break
        if t > tlimit:
            break
    return -1.0, 0, 0, 0, 0


@njit(cache=True, parallel=True)
def _primary(grid, brick, o, D, pix, oid, depth, ids, vox, face):
    for k in prange(pix.shape[0]):
        i = pix[k]
        dx, dy, dz = D[i, 0], D[i, 1], D[i, 2]
        t, ix, iy, iz, axis = _march(grid, brick, o[0], o[1], o[2], dx, dy, dz, depth[i])
        if t >= 0.0 and t < depth[i]:
            depth[i] = t
            ids[i] = oid
            vox[i, 0], vox[i, 1], vox[i, 2] = ix, iy, iz
            d = dx if axis == 0 else (dy if axis == 1 else dz)
            face[i] = axis * 2 + (0 if d > 0 else 1)  # even = faces -axis


@njit(cache=True)
def _solid(grid, x, y, z):
    if x < 0 or y < 0 or z < 0 or x >= grid.shape[0] or y >= grid.shape[1] or z >= grid.shape[2]:
        return 0
    return 1 if grid[x, y, z] != 0 else 0


@njit(cache=True, parallel=True)
def _surface(grid, o, D, pix, depth, vox, face, mat, ao, rnd):
    """Material, smooth ambient occlusion and a per-voxel random for hit pixels."""
    for k in prange(pix.shape[0]):
        i = pix[k]
        ix, iy, iz = vox[i, 0], vox[i, 1], vox[i, 2]
        mat[i] = grid[ix, iy, iz]
        axis, sign = face[i] // 2, (1 if face[i] % 2 else -1)
        base = np.array((ix, iy, iz))
        base[axis] += sign
        a1, a2 = (axis + 1) % 3, (axis + 2) % 3
        t = depth[i]
        f1 = o[a1] + D[i, a1] * t - vox[i, a1]
        f2 = o[a2] + D[i, a2] * t - vox[i, a2]
        f1 = min(max(f1, 0.0), 1.0)
        f2 = min(max(f2, 0.0), 1.0)
        total = 0.0
        for c1 in range(2):
            for c2 in range(2):
                p = base.copy()
                p[a1] += 2 * c1 - 1
                s1 = _solid(grid, p[0], p[1], p[2])
                q = base.copy()
                q[a2] += 2 * c2 - 1
                s2 = _solid(grid, q[0], q[1], q[2])
                r = p.copy()
                r[a2] += 2 * c2 - 1
                cn = _solid(grid, r[0], r[1], r[2])
                v = 0.0 if (s1 and s2) else (3 - s1 - s2 - cn) / 3.0
                total += v * (f1 if c1 else 1 - f1) * (f2 if c2 else 1 - f2)
        ao[i] = 0.35 + 0.65 * total
        h = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791)
        rnd[i] = ((h % 1009) / 1009.0) - 0.5


@njit(cache=True, parallel=True)
def _shadow(grid, brick, O, d, pix, lit):
    for k in prange(pix.shape[0]):
        i = pix[k]
        if lit[i] == 0:
            continue
        t, _, _, _, _ = _march(grid, brick, O[k, 0], O[k, 1], O[k, 2], d[0], d[1], d[2], 1e9)
        if t >= 0.0:
            lit[i] = 0


@njit(cache=True)
def _splat(layer, depth, xs, ys, ds, cols, rads, additive):
    h, w = layer.shape[0], layer.shape[1]
    for k in range(xs.shape[0]):
        r = rads[k]
        x0, x1 = int(math.floor(xs[k] - r + 0.5)), int(math.floor(xs[k] + r + 0.5))
        y0, y1 = int(math.floor(ys[k] - r + 0.5)), int(math.floor(ys[k] + r + 0.5))
        for y in range(max(y0, 0), min(y1 + 1, h)):
            for x in range(max(x0, 0), min(x1 + 1, w)):
                if ds[k] > depth[y * w + x]:
                    continue
                for c in range(3):
                    if additive:
                        layer[y, x, c] += cols[k, c]
                    elif cols[k, c] > layer[y, x, c]:
                        layer[y, x, c] = cols[k, c]


# ------------------------------------------------------------------ drawing in 3D
def glow_line(layer, cam, depth, pts, color, radius=0.6, bias=0.3):
    """Add a polyline to a glow layer, hidden where voxels are in front."""
    pts = np.asarray(pts, np.float64)
    out_x, out_y, out_d = [], [], []
    for a, b in zip(pts[:-1], pts[1:]):
        x, y, _, ok = cam.project(np.stack([a, b]))
        if not ok.all():
            continue
        n = int(min(1500, max(2, math.hypot(x[1] - x[0], y[1] - y[0]) * 1.4)))
        p = a + (b - a) * np.linspace(0, 1, n)[:, None]
        px, py, pd, _ = cam.project(p)
        out_x.append(px)
        out_y.append(py)
        out_d.append(pd)
    if not out_x:
        return
    xs, ys, ds = np.concatenate(out_x), np.concatenate(out_y), np.concatenate(out_d) - bias
    cols = np.tile(np.asarray(color, np.float32), (len(xs), 1))
    _splat(layer, depth, xs, ys, ds, cols, np.full(len(xs), radius), False)


def particles(layer, cam, depth, pts, colors, sizes, additive=True, max_px=14.0):
    """Little cubes (drawn as squares). `sizes` are in world units."""
    if len(pts) == 0:
        return
    x, y, d, ok = cam.project(pts)
    z = np.maximum((np.asarray(pts) - cam.pos) @ cam.f, 1e-3)
    r = np.clip(np.asarray(sizes) / z / cam.ty * H / 4, 0.3, max_px)
    cols = np.ascontiguousarray(np.broadcast_to(np.asarray(colors, np.float32), (len(x), 3)))
    _splat(layer, depth, x[ok], y[ok], d[ok], cols[ok], r[ok], additive)


# ------------------------------------------------------------------ render
def _rect_pixels(cam, obj):
    """Pixels that can possibly see the object (screen box of its bounds)."""
    nx, ny, nz = obj.grid.shape
    corners = np.array([[x, y, z] for x in (0, nx) for y in (0, ny) for z in (0, nz)], np.float64)
    x, y, _, ok = cam.project(obj.to_world(corners))
    if not ok.all():
        return np.arange(N)
    x0, x1 = max(0, int(x.min()) - 1), min(W, int(x.max()) + 2)
    y0, y1 = max(0, int(y.min()) - 1), min(H, int(y.max()) + 2)
    if x0 >= x1 or y0 >= y1:
        return np.zeros(0, np.int64)
    return (np.arange(y0, y1)[:, None] * W + np.arange(x0, x1)[None, :]).ravel()


class Frame:
    """G-buffer and HDR colour of one rendered frame."""

    def __init__(self, cam):
        self.cam = cam
        self.D = cam.rays()
        self.depth = np.full(N, 1e9)
        self.ids = np.full(N, -1, np.int32)
        self.normal = np.zeros((N, 3))
        self.P = np.zeros((N, 3))
        self.mat = np.zeros(N, np.uint8)
        self.color = np.zeros((N, 3), np.float32)


def render(cam, objs, background, sun_dir=(0.5, 0.7, 0.5), sun=(1.6, 1.5, 1.35),
           sky=(0.20, 0.26, 0.40), ground=(0.10, 0.09, 0.11), shadows=True, extra=None):
    fr = Frame(cam)
    D = fr.D
    vox = np.zeros((N, 3), np.int64)
    face = np.zeros(N, np.int64)
    local = []
    for k, ob in enumerate(objs):
        o = ob.to_local(cam.pos)
        Dl = D @ ob.rot / ob.scale
        local.append((o, Dl))
        pix = _rect_pixels(cam, ob)
        if len(pix):
            _primary(ob.grid, ob.brick, o, Dl, pix, k, fr.depth, fr.ids, vox, face)

    ao = np.ones(N, np.float32)
    rnd = np.zeros(N, np.float32)
    for k, ob in enumerate(objs):
        pix = np.flatnonzero(fr.ids == k)
        if not len(pix):
            continue
        o, Dl = local[k]
        _surface(ob.grid, o, Dl, pix, fr.depth, vox, face, fr.mat, ao, rnd)
        if ob.ao != 1.0:
            ao[pix] = 1 - (1 - ao[pix]) * ob.ao
        normals = np.zeros((6, 3))
        for a in range(3):
            normals[2 * a, a], normals[2 * a + 1, a] = -1, 1
        fr.normal[pix] = (normals @ ob.rot.T)[face[pix]]

    hit = np.flatnonzero(fr.ids >= 0)
    miss = np.flatnonzero(fr.ids < 0)
    fr.color[miss] = background(D[miss])
    if not len(hit):
        return fr
    P = cam.pos + D[hit] * fr.depth[hit, None]
    fr.P[hit] = P
    n = fr.normal[hit]
    L = np.array(sun_dir, np.float64)
    L /= np.linalg.norm(L)
    ndl = np.clip(n @ L, 0, 1)
    lit = np.zeros(N, np.uint8)
    lit[hit] = ndl > 0
    if shadows:
        for ob in objs:
            if not ob.shadows:
                continue
            todo = lit[hit] > 0
            pix = hit[todo]
            if not len(pix):
                break
            start = ob.to_local(P[todo] + n[todo] * 0.02 * ob.scale)
            _shadow(ob.grid, ob.brick, np.ascontiguousarray(start), L @ ob.rot / ob.scale, pix, lit)
    mat = fr.mat[hit]
    alb = ALBEDO[mat] * (1 + rnd[hit] * JITTER[mat] * 2)[:, None]
    a = ao[hit][:, None]
    up = (n[:, 1:2] + 1) / 2
    amb = np.array(ground, np.float32) * (1 - up) + np.array(sky, np.float32) * up
    direct = np.array(sun, np.float32) * (ndl * lit[hit])[:, None]
    light = amb * a + direct * (0.55 + 0.45 * a)
    if extra is not None:
        light = light + extra(P, n) * a
    night = NIGHT[mat] * np.clip(1 - (n @ L + 0.15) * 3, 0, 1)
    fr.color[hit] = alb * light + alb * (EMIT[mat] + night)[:, None]
    return fr


# ------------------------------------------------------------------ post
_BAYER = ((np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16
          - 0.5).astype(np.float32)
BAYER = np.tile(_BAYER, (H // 4, W // 4))
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
VIGNETTE = (1 - 0.38 * np.clip(((_xx / W - 0.5) * 1.5) ** 2 + ((_yy / H - 0.5) * 1.25) ** 2, 0, 1))[..., None]


def post(hdr, glow=None, exposure=1.0, bloom=0.75, levels=44):
    """HDR (H,W,3) -> 8-bit image: bloom, filmic tone map, dithered palette."""
    img = hdr.astype(np.float32)
    if glow is not None:
        img = img + glow
    bright = np.maximum(img - 0.75, 0)
    if glow is not None:
        bright = bright + glow * 0.8
    small = bright.reshape(H // 4, 4, W // 4, 4, 3).mean((1, 3))
    near = ndimage.gaussian_filter(small, (1.4, 1.4, 0))
    wide = ndimage.gaussian_filter(small, (7, 7, 0))
    halo = (near + wide * 1.3).repeat(4, 0).repeat(4, 1)
    halo = ndimage.uniform_filter(halo, (5, 5, 1))
    img = (img + halo * bloom) * exposure * VIGNETTE
    img = np.clip(img * (2.51 * img + 0.03) / (img * (2.43 * img + 0.59) + 0.14), 0, 1)
    img = img ** (1 / 2.2)
    img = np.round(img * levels + BAYER[..., None] * 0.9) / levels
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
