# Checks of formulas in Theorem 9 and Theorem 11, floating point, numpy only for random numbers and arrays.
# 1. curvature along a foliation with shear;  2. the flux algebra of Theorem 11 at random fluxes;
# 3. Theorem 11 on complete solutions;  4. the two steps and the final inequality in the proof of Theorem 9(b).
import itertools, math
import numpy as np
rng = np.random.default_rng(7)
N = 6

# ---------- forms with constant coefficients in an orthonormal coframe: dict {increasing index tuple: number}
def sort_sign(ix):
    if len(set(ix)) < len(ix): return None, 0
    s = 1
    for i in range(len(ix)):
        for j in range(i): s *= 1 if ix[j] < ix[i] else -1
    return tuple(sorted(ix)), s
def form(*terms):
    out = {}
    for c, ix in terms:
        k, s = sort_sign(ix)
        if s: out[k] = out.get(k, 0.) + s*c
    return out
def plus(a, b, m=1.): return form(*[(v, k) for k, v in a.items()], *[(m*v, k) for k, v in b.items()])
def wedge(a, b): return form(*[(x*y, i+j) for i, x in a.items() for j, y in b.items()])
def star(a):
    out = {}
    for ix, v in a.items():
        rest = tuple(i for i in range(N) if i not in ix)
        out[rest] = out.get(rest, 0.) + v*sort_sign(ix+rest)[1]
    return out
def sq(a): return sum(v*v for v in a.values())
def top(a, b): return sum(v*b.get(k, 0.) for k, v in a.items())          # scalar product
def d(a, de):
    out = {}
    for ix, v in a.items():
        for n, i in enumerate(ix):
            out = plus(out, wedge(wedge({ix[:n]: v*(-1)**n}, de[i]), {ix[n+1:]: 1.}))
    return out
def inside(i, a): return form(*[(v*(-1)**ix.index(i), tuple(j for j in ix if j != i)) for ix, v in a.items() if i in ix])
def legs(a, k, m): return {ix: v for ix, v in a.items() if sum(i < m for i in ix) == k}
def size(a): return max([abs(v) for v in a.values()]+[0.])
eps = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]

# ---------- curvature from the structure constants c[a][b][c], [e_b,e_c] = c^a_bc e_a, de^a = -c^a_bc e^b e^c / 2
def constants(de):
    n = len(de); c = np.zeros((n, n, n))
    for a in range(n):
        for (i, j), v in de[a].items(): c[a, i, j] -= v; c[a, j, i] += v
    return c
def connection(c):                                                       # G[i,j,k] = <nabla_i e_j, e_k>
    return .5*(np.einsum('kij->ijk', c)-np.einsum('ijk->ijk', c)+np.einsum('jki->ijk', c))
def ricci(c):
    G = connection(c)
    R = np.einsum('jkm,iml->ijkl', G, G)-np.einsum('ikm,jml->ijkl', G, G)-np.einsum('mij,mkl->ijkl', c, G)
    return np.einsum('kijk->ij', R)                                      # sum over k of <R(e_k,e_i)e_j, e_k>
def geometry(c, m):                                                      # first m directions along the planes
    G = connection(c); S = np.zeros((m, N-m, N-m))
    for a in range(m): S[a] = .5*(G[m:, a, m:]+G[m:, a, m:].T)
    theta = np.trace(S, axis1=1, axis2=2); C2 = .5*(c[:m, m:, m:]**2).sum()
    leaf = np.trace(ricci(c[:m, :m, :m])) if m > 1 else 0.
    return (S**2).sum(), (theta**2).sum(), leaf, C2, np.trace(ricci(c)[:m, :m])

# ---------- 1. sum Ric(e_a,e_a) = scal_leaf + |C|^2/2 + sum theta^2 - sum |S|^2 on unimodular groups
def algebra(kind, frame):
    c = np.zeros((6, 6, 6))
    for q, off in ((kind[0], 0), (kind[1], 3)):
        for a, b, e in eps: c[off+e, off+a, off+b] += q[e]; c[off+e, off+b, off+a] -= q[e]
    inv = np.linalg.inv(frame)                                           # new e_i = frame[j,i] old e_j
    return np.einsum('ka,abc,bi,cj->kij', inv, c, frame, frame)
w1 = 0.; bad1 = 9.
su2, sl2 = (1., 1., 1.), (1., 1., -1.)
half = np.array([1., 0., 1.])/2**.5                                      # e_1 + e_3 is nilpotent for sl2, e_2 acts on it
for kind, planes in (((su2, su2), 'diagonal'), ((sl2, su2), 'triangular'), ((sl2, sl2), 'triangular')):
    for m in (1, 2, 3):
        for trial in range(5):
            if planes == 'diagonal': sub = np.vstack([np.eye(3), np.eye(3)]) if m != 2 else np.array([[1., 0, 0, 0, 0, 0], [0, 0, 0, 1., 0, 0]]).T
            else: sub = np.array([[0, 1., 0, 0, 0, 0], [*half, 0, 0, 0], [0, 0, 0, 0, 0, 1.]]).T
            frame = None
            while frame is None or np.linalg.cond(frame) > 30:              # a random frame, not too far from orthogonal
                frame = np.hstack([sub[:, :m]@(np.eye(m)+.4*rng.normal(size=(m, m))), rng.normal(size=(6, 6-m))])
            c = algebra(kind, frame)
            assert abs(c[m:, :m, :m]).max() < 1e-8                       # the planes are integrable
            s2, th2, leaf, C2, ric = geometry(c, m); scale = 1+s2+th2+abs(leaf)+C2
            w1 = max(w1, abs(ric-(leaf+.5*C2+th2-s2))/scale)
            if planes != 'diagonal' and m > 1: bad1 = min(bad1, abs(ric-(leaf+.5*C2-s2))/scale)
print('1. curvature along the leaves: relative residual %.1e; control without the squares of the traces: at least %.1e' % (w1, bad1))

# ---------- 2. flux algebra, Lambda = 1; every component is allowed except F_(8-p) transverse to the planes
def sides(p, C, H, F, t, Lam, wrong=0.):
    m = p-3; vp = {tuple(range(m, 6)): 1.}
    ric = sum(.5*sq(inside(a, H))+.5*sum(sq(inside(a, f)) for f in F.values())+.5*t-.25*(t+sum(sq(f) for f in F.values())) for a in range(m))
    H0, F0 = legs(H, 0, m), legs(F.get(6-p, {}), 0, m)
    f1 = [legs(inside(a, F[8-p]), 0, m) for a in range(m)]
    tch = top(sum_forms([wedge(C[a], f1[a]) for a in range(m)]), vp)-top(wedge(H0, F0), vp)   # = <C, *f> - (-1)^p <H0, *F0>
    def perp_star(f):                                                    # star on the space across the planes
        return form(*[(v*sort_sign(ix+r)[1], r) for ix, v in f.items() for r in [tuple(i for i in range(m, 6) if i not in ix)]])
    s1 = sum(sq(plus(C[a], perp_star(f1[a]), -1.)) for a in range(m))
    s2 = sq(plus(H0, perp_star(F0), (-1)**p))
    right = 4*Lam+.5*s1+.5*s2+tch-t-(.5+wrong)*sq(legs(H, 2, m))-sq(legs(H, 3, m))
    for q, f in F.items():
        if q > 8-p: right += sum(((p+q-4)/4-k/2)*sq(legs(f, k, m)) for k in range(4))
    return ric, right, tch
def sum_forms(L):
    out = {}
    for x in L: out = plus(out, x)
    return out
w2 = 0.; bad2 = 9.
for p in (4, 5, 6):
    m = p-3; done = 0
    while done < 20:
        rnd = lambda q, s=1.: {ix: s*rng.normal() for ix in itertools.combinations(range(6), q)}
        C = [{ix: rng.normal() for ix in itertools.combinations(range(m, 6), 2)} for a in range(m)]
        H = rnd(3); F = {q: rnd(q, .5) for q in range(p % 2, 7, 2)}
        F[8-p] = {k: v for k, v in F[8-p].items() if legs({k: v}, 0, m) == {}}
        others = [(q, sq(f)) for q, f in F.items() if q != 6-p]
        x = 2*sq(H)+(p-3)*(4+sum(v for q, v in others))-sum((5-q)*v for q, v in others)
        if x <= 0: continue
        r = math.sqrt(x/2/sq(F[6-p])); F[6-p] = {k: r*v for k, v in F[6-p].items()}
        t = 4+sum(sq(f) for f in F.values())                             # now (eq) holds with Lambda = 1
        C2 = sum(sq(c) for c in C)
        ric, right, tch = sides(p, C, H, F, t, 1.)
        w2 = max(w2, abs(.5*C2-ric-right)/(1+t)); done += 1
        if m > 1: bad2 = min(bad2, abs(.5*C2-ric-sides(p, C, H, F, t, 1., .5)[1])/(1+t))
print('2. flux algebra of Theorem 11, p = 4, 5, 6: relative residual %.1e; control with another coefficient of H_2: at least %.1e' % (w2, bad2))

# ---------- 3. complete solutions
def equations(p, de, H, F, Lam, t, eps_ch):                              # largest residual of all equations, constant A and phi
    m = p-3; vp = {tuple(range(m, 6)): 1.}; Z = {}; get = lambda q: F.get(q, Z); r = []
    c = constants(de); Ric = ricci(c); s = sum(sq(f) for f in F.values())
    r += [size(d(de[a], de)) for a in range(6)]+[abs(4*Lam-t+s), abs(-2*sq(H)+sum((5-q)*sq(f) for q, f in F.items())-(p-3)*t)]
    for i in range(6):
        for j in range(6):
            v = .5*top(inside(i, H), inside(j, H))+.5*sum(top(inside(i, f), inside(j, f)) for f in F.values())
            if i == j: v += .5*t*(i < m)-.25*(t+s)
            r.append(abs(Ric[i, j]-v))
    r.append(size(d(H, de)))
    for q in range(p % 2, 7, 2):
        x = plus(d(get(q), de), wedge(H, get(q-2)), -1.)
        if q == 8-p: x = plus(x, vp, -eps_ch*t)
        r.append(size(x)); r.append(size(plus(d(star(get(q)), de), wedge(H, star(get(q+2))))))
    y = d(star(H), de)
    for q in range(p % 2, 5, 2): y = plus(y, wedge(get(q), star(get(q+2))), -1.)
    return max(r+[size(y)])
rep = []
# (a) S^3 x S^3, nearly Kaehler, Lambda = -2/3, no net source, all fluxes with the parity of O6-planes along an S^3
h = 3**-.5; de = [None]*6
for a, b, e in eps:
    de[a] = form((-1., (b, e)), (-1/3, (3+b, 3+e))); de[3+a] = form((-1., (b, 3+e)), (1., (e, 3+b)))
H = form((-h, (3, 4, 5)), *[(h, (b, e, 3+a)) for a, b, e in eps])
F = {0: {(): h}, 2: form(*[(1/3, (a, 3+a)) for a in range(3)]), 4: form(*[(h, (b, e, 3+b, 3+e)) for a, b, e in eps]), 6: {(0, 1, 2, 3, 4, 5): -1.}}
res = equations(6, de, H, F, -2/3, 0., 1); c = constants(de); s2, th2, leaf, C2, ric = geometry(c, 3)
left = s2-th2-leaf+.5*sq(legs(H, 2, 3))+sq(legs(H, 3, 3)); right = sides(6, [legs(de[a], 0, 3) for a in range(3)], H, F, 0., -2/3)[1]+.5*sq(legs(H, 2, 3))+sq(legs(H, 3, 3))
rep.append(('S3xS3, Lambda = -2/3, p = 6', res, left, right, -1.))
# (b) Example 8, Lambda = 1; the surface of p = 4 is written as a solvable group, which is enough at a point
lo, hi = 0., 1.
for _ in range(200):
    R = .5*(lo+hi); lo, hi = (R, hi) if 9*R**3+77*R**2+43*R < 1 else (lo, R)
P = (1+3*R)*math.sqrt(2/(R*(1+R))); q = math.sqrt(2*(1+R)/R); f = math.sqrt(8/(1-R)); cc = math.sqrt(2*(1-9*R*R)/(1-R*R))
al, g, k = P*R**.5, cc*R**.5, f*R**.5; t = 14+18*R
# p = 4: order Y, u1, u2, Z, X, W
de = [form((-P, (4, 5))), {}, form((-2., (1, 2))), {}, {}, form((q, (4, 0)))]
H = form((2., (0, 4, 5)), (al, (3, 1, 2))); F = {2: form((f, (4, 3)), (g, (4, 5))), 4: form((cc, (0, 1, 2, 3)), (-k, (0, 1, 2, 5)))}
def example(p, de, H, F):
    m = p-3; c = constants(de); s2, th2, leaf, C2, ric = geometry(c, m)
    best = min((equations(p, de, H, F, 1., t, e), e) for e in (1, -1)); e = best[1]
    # Theorem 11 is written for the sign +; for the sign - replace F by -F
    G = {j: {ix: e*v for ix, v in x.items()} for j, x in F.items()}
    right = sides(p, [legs(de[a], 0, m) for a in range(m)], H, G, t, 1.)[1]
    return best[0], s2-th2-leaf, right
r4 = example(4, de, H, F); rep.append(('Example 8, p = 4', *r4, .5*q*q))
# p = 5: order E, Y, e4, e5, X, W; orientation E Y e4 e5 X W
de = [form((-al, (2, 3))), form((-P, (4, 5))), form((4/al, (3, 0))), form((4/al, (0, 2))), {}, form((q, (4, 1)))]
F = {1: {(4,): f}, 3: form((cc, (1, 2, 3)), (g, (0, 4, 5)))}; F[5] = {ix: -v for ix, v in star({(4,): k}).items()}
r5 = example(5, de, form((2., (1, 4, 5))), F); rep.append(('Example 8, p = 5', *r5, .5*q*q))
w3 = 0.
for name, res, left, right, want in rep:
    print('3. %-28s all equations %.1e; Theorem 11: left %.9f, right %.9f, by hand %.9f' % (name, res, left, right, want))
    w3 = max(w3, res, abs(left-want), abs(right-want))
bad3 = min(equations(5, de, form((2.1, (1, 4, 5))), F, 1., t, e) for e in (1, -1))
print('   control, one coefficient of H changed: %.1e' % bad3)

# ---------- 4. Theorem 9(b): planes along SU(2)-orbits, metric with three different radii L_a, connection s_ab over a flat torus
w4 = 0.; low = 9.; bad4 = 0.
for trial in range(40):
    L = np.exp(.6*rng.normal(size=3)); s = rng.normal(size=(3, 3)); de = [{} for _ in range(6)]
    leg = [form((1/L[a], (a,)), *[(-s[a, j], (3+j,)) for j in range(3)]) for a in range(3)]     # sigma^a = e^a/L_a - A^a
    for a, b, e in eps: de[a] = {ix: -L[a]*v for ix, v in wedge(leg[b], leg[e]).items()}        # d sigma^a = - sigma^b sigma^c
    kap = np.array([L[a]/L[b]/L[e] for a, b, e in eps]); c = constants(de); Ric = np.diag(ricci(c))[:3]
    C = np.array([[legs(de[a], 0, 3).get(tuple(sorted((3+u, 3+v))), 0.)*(1 if u < v else -1) for _, u, v in eps] for a in range(3)])
    F0, h0 = rng.normal(size=2); ff = F0*h0*C/(F0**2+kap[:, None]**2); hh = -kap[:, None]*ff/F0; tt = (C*ff).sum()+F0*h0
    F2 = form(*[(ff[a, j], (a, 3+j)) for a in range(3) for j in range(3)])
    H = form((-h0, (3, 4, 5)), *[(hh[a, j], (b, e, 3+j)) for a, b, e in eps for j in range(3)])
    x = plus(plus(d(F2, de), H, -F0), {(3, 4, 5): 1.}, -tt); y = plus(d(star(H), de), star(F2), -F0)
    w4 = max(w4, size(legs(x, 0, 3)), size(legs(x, 2, 3)), size(legs(y, 2, 3)))
    RF = np.array([.5*(kap[a]**2-(kap[b]-kap[e])**2) for a, b, e in eps]); c2 = (C**2).sum(1); w = kap/kap.sum()
    w4 = max(w4, abs(Ric.sum()-RF.sum()-.5*c2.sum())/(1+c2.sum()))
    low = min(low, (w*(Ric-RF-.5*c2)).sum())
    ff = F0*h0*C/(F0**2-kap[:, None]**2); H = form((-h0, (3, 4, 5)), *[(-kap[a]*ff[a, j]/F0, (b, e, 3+j)) for a, b, e in eps for j in range(3)])
    bad4 = max(bad4, size(legs(plus(d(star(H), de), star(form(*[(ff[a, j], (a, 3+j)) for a in range(3) for j in range(3)])), -F0), 2, 3)))
print('4. orbits of SU(2): residual %.1e; the integrand of Step 3 (ii) is at most %.1e; control with the other sign of Q^2: %.1e' % (w4, -low, bad4))

def inequality(n):                                                       # samples of X and X + 2Y with Lambda = 1
    r = 1-10**rng.uniform(-6, 0, n)*.999; k = 10**rng.uniform(-5, 4, (n, 3)); N0 = (10+4*r)/(1+r)
    k *= np.where(rng.random((n, 3)) < .3, 10**rng.uniform(-3, 0, (n, 3)), 1.)
    D = (1+k)/r[:, None]-1-k/(1+r)[:, None]; mu = rng.dirichlet([.4]*3, n); phi = mu*N0[:, None]/D
    F02 = (6+(k*phi).sum(1))/(1-r*r); kap = np.sqrt(k*F02[:, None]); T = kap.sum(1); w = kap/T[:, None]
    A2 = ((1+k)/r[:, None])**2; eta = (k*phi).sum(1); ph = phi.sum(1); RF = np.stack([.5*(kap[:, a]**2-(kap[:, b]-kap[:, e])**2) for a, b, e in eps], 1)
    X = .5*T**2-(kap**2).sum(1)+.5*(A2*phi).sum(1)-3-.5*ph-eta
    E = (w*(.5*A2*phi+RF-1-.5*phi-.5*(eta[:, None]-k*phi))).sum(1)
    return X, X+2*E                                                    # E is called Y in the paper
X, Y = inequality(200000)
print('   X + 2Y: smallest value %.3f in 200000 samples; control, X alone: smallest value %.1e' % (Y.min(), X.min()))
good = w1 < 1e-9 and w2 < 1e-9 and w3 < 1e-9 and w4 < 1e-9 and low > -1e-9 and Y.min() > 0
fails = bad1 > 1e-6 and bad2 > 1e-6 and bad3 > 1e-3 and bad4 > 1e-3 and X.min() < 0
print('RESULT leaves: '+('all residuals below 1e-9, X + 2Y is positive, the controls fail' if good and fails else 'NOT AS STATED'))
raise SystemExit(0 if good and fails else 1)
