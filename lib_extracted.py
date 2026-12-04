# Geometry and planners, extracted verbatim from benchmark.ipynb cells 3 and 5.
import math, heapq, numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra as sp_dijkstra
# ===== 3. Geometry: exact validator, supercover LOS, legacy Bresenham LOS =====
# Convention: blocked[r,c]==True means obstacle. A point robot moves between CELL CENTERS.
# A segment is LEGAL iff it shares no point with any blocked CLOSED unit cell (touching counts as blocked).
# In doubled integer coordinates, centre of cell (r,c) is (2r,2c) and its square is [2r-1,2r+1]x[2c-1,2c+1].

def validator_legal(blocked, p, q):
    """INDEPENDENT exact validator. Pure integer segment-vs-closed-square test (bounding-box overlap +
    corner cross-product signs). It shares no code or logic with the supercover traversal below."""
    (r0, c0), (r1, c1) = p, q
    n0, n1 = blocked.shape
    rlo, rhi = max(min(r0, r1) - 1, 0), min(max(r0, r1) + 1, n0 - 1)
    clo, chi = max(min(c0, c1) - 1, 0), min(max(c0, c1) + 1, n1 - 1)
    sub = blocked[rlo:rhi + 1, clo:chi + 1]
    if not sub.any(): return True
    br, bc = np.nonzero(sub); br = br + rlo; bc = bc + clo
    ax, ay, bx, by = 2 * r0, 2 * c0, 2 * r1, 2 * c1            # doubled segment endpoints
    X0, X1 = 2 * br - 1, 2 * br + 1; Y0, Y1 = 2 * bc - 1, 2 * bc + 1
    ov = (np.minimum(ax, bx) <= X1) & (np.maximum(ax, bx) >= X0) & (np.minimum(ay, by) <= Y1) & (np.maximum(ay, by) >= Y0)
    if not ov.any(): return True
    dx, dy = bx - ax, by - ay
    def side(x, y): return dx * (y - ay) - dy * (x - ax)       # exact integer cross product
    s = np.stack([side(X0, Y0), side(X0, Y1), side(X1, Y0), side(X1, Y1)])
    straddle = (s.min(axis=0) <= 0) & (s.max(axis=0) >= 0)     # line meets the closed square
    return not bool((ov & straddle).any())

def supercover_cells(p, q):
    """All cells whose closed square meets the segment between centres p and q (exact integer arithmetic).
    On an exact grid-vertex crossing all four cells around the vertex are included."""
    (r0, c0), (r1, c1) = p, q
    dr, dc = r1 - r0, c1 - c0
    sr = 1 if dr > 0 else -1; sc = 1 if dc > 0 else -1
    adr, adc = abs(dr), abs(dc)
    r, c = r0, c0
    cells = [(r, c)]
    # error term in units of 1/(2*adr*adc): compare (2i+1)*adc vs (2j+1)*adr
    i = j = 0
    while i < adr or j < adc:
        lhs = (2 * i + 1) * adc; rhs = (2 * j + 1) * adr
        if lhs == rhs:                       # passes exactly through a vertex: add both side cells and the diagonal one
            cells.append((r + sr, c)); cells.append((r, c + sc))
            r += sr; c += sc; i += 1; j += 1
        elif lhs < rhs:
            r += sr; i += 1
        else:
            c += sc; j += 1
        cells.append((r, c))
    return cells

def los_supercover(blocked, p, q):
    if p == q: return True
    for (r, c) in supercover_cells(p, q):
        if blocked[r][c]: return False
    return True

def los_bresenham(blocked, p, q):
    """LEGACY test: plain Bresenham cell traversal (one cell per step, no vertex handling).
    CHECK: make sure this matches the legacy test used in the paper; edit here if it differs."""
    (r0, c0), (r1, c1) = p, q
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr = 1 if r1 > r0 else -1; sc = 1 if c1 > c0 else -1
    r, c = r0, c0; err = dr - dc
    while True:
        if blocked[r][c]: return False
        if (r, c) == (r1, c1): return True
        e2 = 2 * err
        if e2 > -dc: err -= dc; r += sr
        if e2 < dr: err += dr; c += sc

def seg_category(p, q):
    dr, dc = abs(q[0] - p[0]), abs(q[1] - p[1])
    if dr == 0 or dc == 0: return "Axis-aligned"
    if dr == dc: return "45-degree diagonal"
    g = math.gcd(dr, dc)
    if (dr // g) % 2 == 1 and (dc // g) % 2 == 1: return "Vertex-crossing"
    return "General"


# ===== 5. Planners (pure Python, instrumented) =====
# All grid planners: 8-connected, step cost 1 / sqrt(2), NO corner cutting, Euclidean heuristic,
# ties broken by (row, col). "explored" = nodes removed from OPEN and expanded (stale entries are skipped, not counted).
# JPS additionally reports `scanned` = cells examined during jumps, so its work can be compared in the same unit.
SQ2 = math.sqrt(2.0)
DIRS8 = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
INF = float("inf")

class Grid:
    def __init__(self, blocked):
        self.np = np.asarray(blocked, bool); self.n = self.np.shape[0]; self.m = self.np.shape[1]
        self.BL = self.np.tolist()
    def free(self, r, c): return 0 <= r < self.n and 0 <= c < self.m and not self.BL[r][c]
    def nbrs(self, r, c):
        BL = self.BL; n = self.n; m = self.m
        for dr, dc in DIRS8:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < m and not BL[nr][nc]:
                if dr and dc:
                    if BL[r + dr][c] or BL[r][c + dc]: continue
                    yield nr, nc, SQ2
                else: yield nr, nc, 1.0

def _path(par, s, g):
    out = [g]
    while out[-1] != s: out.append(par[out[-1]])
    return out[::-1]

def best_first(G, s, g, mode):
    gr, gc = g; h = lambda r, c: math.hypot(r - gr, c - gc)
    gs = {s: 0.0}; par = {s: s}; closed = set(); exp = 0
    heap = [((0.0 if mode == "dijkstra" else h(*s)), s[0], s[1])]
    while heap:
        _, r, c = heapq.heappop(heap); u = (r, c)
        if u in closed: continue
        closed.add(u); exp += 1
        if u == g: break
        gu = gs[u]
        for nr, nc, w in G.nbrs(r, c):
            v = (nr, nc)
            if v in closed: continue
            if mode == "greedy":
                if v in par: continue                      # parent fixed at first generation
                par[v] = u; gs[v] = gu + w; heapq.heappush(heap, (h(nr, nc), nr, nc))
            else:
                ng = gu + w
                if ng < gs.get(v, INF):
                    gs[v] = ng; par[v] = u
                    heapq.heappush(heap, (ng + (0.0 if mode == "dijkstra" else h(nr, nc)), nr, nc))
    if g not in par: return None
    return dict(path=_path(par, s, g), explored=exp, scanned=0, los_calls=0)

def theta_star(G, s, g, los):
    gr, gc = g; h = lambda r, c: math.hypot(r - gr, c - gc)
    gs = {s: 0.0}; par = {s: s}; closed = set(); exp = 0; calls = 0
    heap = [(h(*s), s[0], s[1])]
    while heap:
        _, r, c = heapq.heappop(heap); u = (r, c)
        if u in closed: continue
        closed.add(u); exp += 1
        if u == g: break
        p = par[u]
        for nr, nc, w in G.nbrs(r, c):
            v = (nr, nc)
            if v in closed: continue
            calls += 1
            if los(G.BL, p, v):
                ng = gs[p] + math.hypot(p[0] - nr, p[1] - nc); pv = p
            else:
                ng = gs[u] + w; pv = u
            if ng < gs.get(v, INF):
                gs[v] = ng; par[v] = pv; heapq.heappush(heap, (ng + h(nr, nc), nr, nc))
    if g not in par: return None
    return dict(path=_path(par, s, g), explored=exp, scanned=0, los_calls=calls)

def lazy_theta_star(G, s, g, los):
    gr, gc = g; h = lambda r, c: math.hypot(r - gr, c - gc)
    gs = {s: 0.0}; par = {s: s}; closed = set(); exp = 0; calls = 0
    heap = [(h(*s), s[0], s[1])]
    while heap:
        _, r, c = heapq.heappop(heap); u = (r, c)
        if u in closed: continue
        p = par[u]
        if p != u:                                            # SetVertex: delayed visibility check
            calls += 1
            if not los(G.BL, p, u):
                best, bp = INF, None
                for nr, nc, w in G.nbrs(r, c):
                    q = (nr, nc)
                    if q in closed and gs[q] + w < best: best, bp = gs[q] + w, q
                par[u] = bp; gs[u] = best
        closed.add(u); exp += 1
        if u == g: break
        p = par[u]
        for nr, nc, w in G.nbrs(r, c):                        # generation: optimistic, no visibility check
            v = (nr, nc)
            if v in closed: continue
            ng = gs[p] + math.hypot(p[0] - nr, p[1] - nc)
            if ng < gs.get(v, INF):
                gs[v] = ng; par[v] = p; heapq.heappush(heap, (ng + h(nr, nc), nr, nc))
    if g not in par: return None
    return dict(path=_path(par, s, g), explored=exp, scanned=0, los_calls=calls)

def jps(G, s, g):
    free = G.free; scans = 0
    def jump_straight(r, c, dr, dc):
        nonlocal scans
        while True:
            r += dr; c += dc
            if not free(r, c): return None
            scans += 1
            if (r, c) == g: return (r, c)
            if dr == 0:                                        # moving along a row: forced neighbours above/below
                for sg in (1, -1):
                    if not free(r + sg, c - dc) and free(r + sg, c): return (r, c)
            else:                                              # moving along a column
                for sg in (1, -1):
                    if not free(r - dr, c + sg) and free(r, c + sg): return (r, c)
    def jump_diag(r, c, dr, dc):
        nonlocal scans
        while True:
            if not (free(r + dr, c) and free(r, c + dc) and free(r + dr, c + dc)): return None   # no corner cutting
            r += dr; c += dc; scans += 1
            if (r, c) == g: return (r, c)
            if jump_straight(r, c, dr, 0) is not None or jump_straight(r, c, 0, dc) is not None: return (r, c)
    def jump(r, c, d):
        return jump_diag(r, c, *d) if d[0] and d[1] else jump_straight(r, c, *d)
    gr, gc = g; h = lambda r, c: math.hypot(r - gr, c - gc)
    gs = {s: 0.0}; par = {s: s}; pdir = {s: None}; closed = set(); exp = 0
    heap = [(h(*s), s[0], s[1])]
    while heap:
        _, r, c = heapq.heappop(heap); u = (r, c)
        if u in closed: continue
        closed.add(u); exp += 1
        if u == g: break
        d = pdir[u]
        if d is None: dirs = DIRS8
        elif d[0] and d[1]: dirs = [(d[0], 0), (0, d[1]), d]
        else:
            dirs = [d]
            if d[0] == 0:
                for sg in (1, -1):
                    if not free(r + sg, c - d[1]) and free(r + sg, c): dirs += [(sg, 0), (sg, d[1])]
            else:
                for sg in (1, -1):
                    if not free(r - d[0], c + sg) and free(r, c + sg): dirs += [(0, sg), (d[0], sg)]
        for dd in dirs:
            jp = jump(r, c, dd)
            if jp is None or jp in closed: continue
            ng = gs[u] + math.hypot(jp[0] - r, jp[1] - c)
            if ng < gs.get(jp, INF):
                dr_, dc_ = jp[0] - r, jp[1] - c; gg = math.gcd(abs(dr_), abs(dc_))
                gs[jp] = ng; par[jp] = u; pdir[jp] = (dr_ // gg, dc_ // gg)
                heapq.heappush(heap, (ng + h(*jp), jp[0], jp[1]))
    if g not in par: return None
    return dict(path=_path(par, s, g), explored=exp, scanned=scans, los_calls=0)

def run_planner(name, G, s, g, los=los_supercover):
    if name == "Dijkstra": return best_first(G, s, g, "dijkstra")
    if name == "A*": return best_first(G, s, g, "astar")
    if name == "Greedy": return best_first(G, s, g, "greedy")
    if name == "Theta*": return theta_star(G, s, g, los)
    if name == "Lazy Theta*": return lazy_theta_star(G, s, g, los)
    if name == "JPS": return jps(G, s, g)
    raise ValueError(name)

# ---- path metrics ----
def path_cost(v): return sum(math.hypot(v[i + 1][0] - v[i][0], v[i + 1][1] - v[i][1]) for i in range(len(v) - 1))
def decompress(v):
    out = [v[0]]
    for a, b in zip(v, v[1:]):
        dr, dc = b[0] - a[0], b[1] - a[1]; gg = math.gcd(abs(dr), abs(dc)) or 1
        for k in range(1, gg + 1): out.append((a[0] + dr // gg * k, a[1] + dc // gg * k))
    return out
def count_turns(v):
    """TURN RULE: a vertex where the heading changes, after decompressing JPS jumps into unit steps and
    ignoring collinear continuations (cross == 0 and dot > 0). Cardinal<->diagonal changes count as turns."""
    segs = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(v, v[1:]) if a != b]
    t = 0
    for (x1, y1), (x2, y2) in zip(segs, segs[1:]):
        if x1 * y2 - x2 * y1 != 0 or x1 * x2 + y1 * y2 < 0: t += 1
    return t
def validate_path(blocked_np, v, s, g):
    if v[0] != s or v[-1] != g: return False
    return all(validator_legal(blocked_np, a, b) for a, b in zip(v, v[1:]))

# ---- independent optimum for the 8-connected grid (SciPy) ----
class GridOptimum:
    def __init__(self, blocked):
        n, m = blocked.shape; self.n, self.m = n, m; free = ~blocked
        rows, cols, w = [], [], []
        idx = np.arange(n * m).reshape(n, m)
        for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            r0, r1 = (0, n - dr); c0, c1 = (0, m - dc) if dc >= 0 else (-dc, m)
            a = (slice(r0, r1), slice(c0, c1)); b = (slice(r0 + dr, r1 + dr), slice(c0 + dc, c1 + dc))
            ok = free[a] & free[b]
            if dr and dc:
                ok &= free[r0:r1, c0 + dc:c1 + dc] & free[r0 + dr:r1 + dr, c0:c1]   # no corner cutting
            u, v = idx[a][ok], idx[b][ok]; ww = np.full(u.shape, math.hypot(dr, dc))
            rows += [u, v]; cols += [v, u]; w += [ww, ww]
        self.graph = csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n * m, n * m))
        self.cache = {}
    def dist(self, s, g):
        k = s[0] * self.m + s[1]
        if k not in self.cache: self.cache[k] = sp_dijkstra(self.graph, indices=k)
        return float(self.cache[k][g[0] * self.m + g[1]])
