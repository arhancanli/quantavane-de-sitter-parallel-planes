"""Fields that depend on one coordinate, with varying warp factor A and dilaton phi (floating point, exact derivatives).
Metric g = dr^2 + g_ij(r) dy^i dy^j on R x R^5. The field equations give the r-derivatives of all fields at one point;
J and f_W are then differentiated along them with a complex step, so no step size enters the result.
Test 1: Lemma 20 (trace identity) for p = 4 to 8, constant subspaces W of dimension 0 to 5 in any position, any number c.
Test 2: Lemma 21 (the current J) for p = 4 and p = 5 with all its squares, H-flux along the planes, a slice part of F_1,
        and independent tension and charge densities. The slice part of dF_3 = H ^ F_1 is not imposed.
Each test has a control that must fail."""
import itertools, sys
import numpy as np
rng = np.random.default_rng(16)
H0 = 1e-30                                                       # complex step
IDX = [list(itertools.combinations(range(6), q)) for q in range(7)]   # index 0 is r, 1 to 5 are the y^i

def sort_sign(I):
    s = 1
    for a in range(len(I)):
        for b in range(a + 1, len(I)):
            if I[a] > I[b]: s = -s
    return tuple(sorted(I)), s
def wedge(f, g):
    out = {}
    for I, x in f.items():
        for J, y in g.items():
            if not set(I) & set(J):
                K, s = sort_sign(I + J); out[K] = out.get(K, 0.0) + s*x*y
    return out
def cut(f, i):                                                   # contraction with the basis vector e_i
    return {tuple(j for j in I if j != i): x*(-1)**I.index(i) for I, x in f.items() if i in I}
def ip(f, g): return sum(x*g.get(I, 0.0) for I, x in f.items())
def sq(f): return ip(f, f)
def add(*terms):                                                 # sum of (number, form)
    out = {}
    for c, f in terms:
        for I, x in f.items(): out[I] = out.get(I, 0.0) + c*x
    return out
def rform(q): return {I: rng.normal() for I in IDX[q]}
def on(f, q, V):                                                 # value of a q-form on the columns of V (slice vectors)
    return sum(x*np.linalg.det(V[[i - 1 for i in I], :]) if q else x for I, x in f.items() if 0 not in I)

def equations(p, E, H, t, tch, eps, Lam, Pi, A1, f1, ell):
    """second derivatives at a point with g = 1, A = phi = 0: A'', phi'', ell', h' for h = H(d_r, ., .), slice parts of F_q'"""
    tot = sum(sq(f) for f in E.values()); lu = 4*A1 - 2*f1 + np.trace(ell)
    A2 = Lam + (tot - t)/4 - lu*A1
    f2 = (-2*sq(H) + sum((5 - q)*sq(f) for q, f in E.items()) - (p - 3)*t)/4 - lu*f1
    ric = -0.25*(t + tot)*np.eye(5) + 0.5*t*Pi
    for f in [H] + list(E.values()):
        c = [cut(f, i) for i in range(1, 6)]; ric += 0.5*np.array([[ip(a, b) for b in c] for a in c])
    h = np.zeros((5, 5)); R = np.zeros((5, 5))
    for i in range(5):
        for j in range(5):
            if i == j: continue
            K, s = sort_sign((0, i + 1, j + 1)); h[i, j] = s*H.get(K, 0.0)
            R[i, j] = sum(ip(E[q + 2], wedge({(i + 1,): 1.0}, wedge({(j + 1,): 1.0}, E[q]))) for q in E if q + 2 in E)
    dF = {q: cut(wedge(H, E[q - 2]), 0) if q - 2 in E else {} for q in E}
    if p in (4, 5): U = tuple(range(p - 2, 6)); dF[8 - p] = add((1, dF[8 - p]), (eps*tch, {U: 1.0}))   # source eps tch dr ^ vol_U
    return A2, f2, -ric - lu*ell, R - lu*h + 2*(ell@h + h@ell), h, dF

def test1(p, n, c, wrong=0.0):
    E = {q: rform(q) for q in range(7) if (q - p) % 2 == 0}; H = rform(3); Lam, t, A1, f1 = rng.normal(size=4)
    ell = rng.normal(size=(5, 5)); ell = (ell + ell.T)/2
    Q = np.linalg.qr(rng.normal(size=(5, 5)))[0][:, :p - 3]; Pi = Q@Q.T
    A2, f2, l1 = equations(p, E, H, t, 0.0, 1.0, Lam, Pi, A1, f1, ell)[:3]
    W = rng.normal(size=(5, n)); lu = 4*A1 - 2*f1 + np.trace(ell)
    def slope(g, l): return np.trace(np.linalg.solve(W.T@g@W, W.T@g@l@W)) if n else 0.0      # (log vol_W)'
    s0 = slope(np.eye(5), ell); s1 = slope(np.eye(5) + 2j*H0*ell, ell + 1j*H0*l1).imag/H0 if n else 0.0
    left = s1 + lu*s0 + (n + 2*c)*(A2 + lu*A1) - 2*(f2 + lu*f1)
    P = W@np.linalg.solve(W.T@W, W.T) if n else np.zeros((5, 5)); N = np.eye(5) - P
    B = np.linalg.qr(np.hstack([W, rng.normal(size=(5, 5 - n))]))[0]; V = np.zeros((6, 6)); V[1:, :5] = B; V[0, 5] = 1
    right = (n + 2*c)*Lam + 0.5*t*(np.trace(Pi@N) - c) + 2*((N@ell@P)**2).sum()
    for q, f, k in [(q, f, n + c - 5) for q, f in E.items()] + [(3, H, -1)]:
        for J in IDX[q]:                                          # components in a frame adapted to W
            x = sum(y*np.linalg.det(V[np.ix_(I, J)]) if q else y for I, y in f.items())
            b = sum(j >= n for j in J); right += (0.5 + wrong)*(b + k)*x*x
    return abs(left - right)/(1 + abs(left))

def test2(p, wrong=0):
    k = p - 3; Ps = tuple(range(1, k + 1)); U = tuple(range(k + 1, 6)); T = (0,) + U; Pi = np.diag([1.0]*k + [0.0]*(5 - k))
    E = {q: rform(q) for q in range(7) if (q - p) % 2 == 0}; H = rform(3); Lam, t, tch, A1, f1 = rng.normal(size=5)
    ell = rng.normal(size=(5, 5)); ell = (ell + ell.T)/2; eps = rng.choice([1.0, -1.0]); be = rng.normal() if p == 5 else 0.0
    if p == 5:                                                    # assumptions of Lemma 21: F_1(K_a) = 0, H(K_1,K_2,.) = beta' dr
        for I in list(E[1]):
            if I[0] in (1, 2): E[1][I] = 0.0
        for I in list(H):
            if 1 in I and 2 in I and 0 not in I: H[I] = 0.0
    A2, f2, l1, h1, h, dF = equations(p, E, H, t, tch, eps, Lam, Pi, A1, f1, ell)
    def J(z):                                                     # u (a' - eps a theta) at r = z (z infinitesimal)
        g = np.eye(5) + 2*z*ell; l = ell + z*l1; A, B1, f, g1 = z*A1, A1 + z*A2, z*f1, f1 + z*f2
        b, b1 = (be + z*h[0, 1], h[0, 1] + z*h1[0, 1]) if p == 5 else (0.0, 0.0)
        G = g[:k, :k]; r2 = np.linalg.det(G); rho = np.sqrt(r2); dr2 = r2*np.trace(np.linalg.solve(G, 2*(g@l)[:k, :k]))
        lift = np.vstack([-np.linalg.solve(G, g[:k, k:]), np.eye(5 - k)]); vU = np.sqrt(np.linalg.det(lift.T@g@lift))
        a = np.exp(4*A - f)*np.sqrt(r2 + b*b); a1 = a*(4*B1 - g1 + (dr2/2 + b*b1)/(r2 + b*b)); u = np.exp(4*A - 2*f)*rho*vU
        F = {q: add((1, {I: x for I, x in E[q].items() if 0 not in I}), (z, dF[q])) for q in (8 - p, 10 - p)}
        th = rho*on(F[8 - p], 8 - p, lift)/vU
        if p == 5: th = th + b/rho*on(F[5], 5, np.hstack([np.eye(5)[:, :2], lift]))/vU
        return u*(a1 + eps*np.exp(4*A)*th), u*a                   # theta is minus the coefficient of vol_U
    ua = J(0.0)[1]; left = J(1j*H0)[0].imag/H0/ua
    def part(f, m): return {I: x for I, x in f.items() if len(set(I) & set(Ps)) == m}
    vol = lambda f: f.get(T, 0.0)
    def ring(f): return {(i,): -vol(wedge({(i,): 1.0}, f)) for i in T}                          # alpha ^ f = -<alpha, ring f> vol
    def star(f, q):
        return {J: vol(wedge({I: x}, {J: 1.0})) for J in itertools.combinations(T, len(T) - q) for I, x in f.items() if not set(I) & set(J)}
    C = [{(0, i): 2*ell[a - 1, i - 1] for i in U} for a in Ps]     # C^a = d Theta^a
    if p == 4:
        X4 = part(E[4], 0); la = 4*A1 - f1 + ell[0, 0]
        s = sq(add((la, {(0,): 1.0}), (-eps, ring(X4)))) + 0.5*sq(add((1, part(H, 0)), (eps, star(part(E[2], 0), 2))))
        s += 0.5*sq(add((1, C[0]), (-eps, star(cut(part(E[4], 1), 1), 3)))) + sq(E[6])
        right = 4*Lam + s + tch - t
    else:
        r = np.sqrt(1 + be*be); c, sn = 1/r, be/r; x = ell[0, 0] + ell[1, 1]; y = h[0, 1]; la = 4*A1 - f1 + c*c*x + c*sn*y
        two = lambda f: cut(cut(part(f, 2), 1), 2); one = lambda f, a: cut(part(f, 1), a)       # f = e^1 ^ e^2 ^ two(f) + ...
        E30, E52, E10, E32 = part(E[3], 0), two(E[5]), part(E[1], 0), two(E[3]); c2, s2 = c*c - sn*sn, 2*sn*c
        s = sq(add((la, {(0,): 1.0}), (-eps, ring(add((c, E30), (sn, E52)))))) + sq(part(E[5], 1))
        s += 0.5*sq(add((1, ring(part(H, 0))), (eps*c, E10), (eps*sn, E32)))
        s += 0.5*sq(add((c2*y - s2*x, {(0,): 1.0}), (eps, ring(add((sn, E30), (-c, E52))))))
        s += 0.5*sq(add((c, C[0]), (sn, one(H, 2)), (-eps, star(one(E[3], 1), 2))))
        s += 0.5*sq(add((c, C[1]), (-sn, one(H, 1)), (-eps, star(one(E[3], 2), 2))))
        right = 4*Lam + s - (1 + c*c)*t/2 + c*tch
    if wrong: right += 0.01*sq(part(H, 0))
    return abs(left - right)/(1 + abs(left))

e1 = max(test1(p, n, c) for p in range(4, 9) for n in range(6) for c in (0, 1, rng.normal()))
w1 = min(test1(p, n, 0, 0.005) for p in (4, 5, 6) for n in (2, 3, 4))
print('Lemma 20, 90 random cases: largest relative error %.1e; control, squares changed by 1 per cent: smallest error %.1e' % (e1, w1))
e2 = {p: max(test2(p) for _ in range(60)) for p in (4, 5)}; w2 = min(test2(p, 1) for p in (4, 5) for _ in range(5))
print('Lemma 21, 60 random cases each: largest relative error p = 4: %.1e, p = 5: %.1e; control, one square changed by 2 per cent: smallest error %.1e' % (e2[4], e2[5], w2))
ok = max(e1, e2[4], e2[5]) < 1e-9 and min(w1, w2) > 1e-7
print('RESULT onecoord: Lemmas 20 and 21 hold, all errors below 1e-9, the controls fail' if ok else 'FAILED'); sys.exit(0 if ok else 1)
