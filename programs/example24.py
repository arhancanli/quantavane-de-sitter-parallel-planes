# Example 24 (fields with Lambda > 0 that fail only in the trace-free Einstein equation on three directions),
# two known solutions, and the inequality in the proof of Theorem 22. Floating point, standard library only.
# Forms are dictionaries {increasing index tuple: coefficient} in an invariant orthonormal coframe.
# Bracket table br[(a,b)] = {c: v} means [e_a,e_b] = v e_c + ...
import random, sys
from math import sqrt

R6 = range(6)

def order(s):
    s = list(s); sign = 1
    if len(set(s)) < len(s): return 0, None
    for i in range(len(s)):
        for j in range(len(s) - 1 - i):
            if s[j] > s[j+1]: s[j], s[j+1] = s[j+1], s[j]; sign = -sign
    return sign, tuple(s)

def form(*terms):
    r = {}
    for v, idx in terms:
        sg, t = order(idx); r[t] = r.get(t, 0.) + sg * v
    return r

def add(a, b, k=1.):
    r = dict(a)
    for t, v in b.items(): r[t] = r.get(t, 0.) + k * v
    return r

def wedge(a, b):
    r = {}
    for s, x in a.items():
        for t, y in b.items():
            sg, o = order(s + t)
            if sg: r[o] = r.get(o, 0.) + sg * x * y
    return r

def size(a): return max([abs(v) for v in a.values()] or [0.])
def square(a): return sum(v * v for v in a.values())
def inner(x, a): return {t[:t.index(x)] + t[t.index(x)+1:]: v * (-1) ** t.index(x) for t, v in a.items() if x in t}

class Space:
    def __init__(self, orientation, br):
        self.sign = order(orientation)[0]
        f = self.f = [[[0.] * 6 for _ in R6] for _ in R6]
        for (a, b), row in br.items():
            for c, v in row.items(): f[a][b][c] += v; f[b][a][c] -= v
        self.de = [{(a, b): -f[a][b][c] for a in R6 for b in range(a + 1, 6) if f[a][b][c]} for c in R6]
    def star(self, a):
        r = {}
        for t, x in a.items():
            c = tuple(i for i in R6 if i not in t); r[c] = r.get(c, 0.) + order(t + c)[0] * self.sign * x
        return r
    def d(self, a):
        r = {}
        for t, x in a.items():
            for i, c in enumerate(t):
                r = add(r, wedge(wedge({t[:i]: 1.}, self.de[c]), {t[i+1:]: 1.}), x * (-1) ** i)
        return r
    def jacobi(self):
        f = self.f
        m = [abs(sum(f[a][b][x] * f[x][c][e] + f[b][c][x] * f[x][a][e] + f[c][a][x] * f[x][b][e] for x in R6))
             for a in R6 for b in range(a) for c in range(b) for e in R6]
        return max(m + [abs(sum(f[a][b][b] for b in R6)) for a in R6])
    def ricci(self):
        f = self.f
        g = [[[(f[a][b][c] - f[b][c][a] + f[c][a][b]) / 2 for c in R6] for b in R6] for a in R6]
        def riem(a, b, c, e): return sum(g[b][c][x] * g[a][x][e] - g[a][c][x] * g[b][x][e] - f[a][b][x] * g[x][c][e] for x in R6)
        return [[sum(riem(a, b, c, a) for a in R6) for c in R6] for b in R6]

def residuals(sp, p, par, La, H, F, t, source):
    """largest error of the flux and scalar equations, and the matrix Ric - (right-hand side of (R))"""
    st, d = sp.star, sp.d; none = {}
    qs = range(p % 2, 7, 2); G = lambda q: F.get(q, none)
    err = [sp.jacobi(), size(d(H))]
    for q in qs:
        x = add(d(G(q)), wedge(H, G(q - 2)), -1.)
        if q == 8 - p: x = add(x, source, -1.)
        err += [size(x), size(add(d(st(G(q))), wedge(H, st(G(q + 2)))))]
    x = d(st(H))
    for q in qs: x = add(x, wedge(G(q), st(G(q + 2))), -1.)
    err.append(size(x))
    err.append(abs(4 * La - t + sum(square(v) for v in F.values())))
    err.append(abs(-2 * square(H) + sum((5 - q) * square(v) for q, v in F.items()) - (p - 3) * t))
    ric = sp.ricci(); M = [[0.] * 6 for _ in R6]
    for a in R6:
        for b in R6:
            rhs = sum(inner(a, X).get(k, 0.) * v for X in [H] + list(F.values()) for k, v in inner(b, X).items()) / 2
            if a == b: rhs += La - (0. if a in par else t / 2)
            M[a][b] = ric[a][b] - rhs
    return max(err), M

def parity(p, par, H, F):
    """numbers of legs along the planes: H even; F_(8-p) odd, F_(6-p) even, and so on"""
    legs = lambda s: sum(i in par for i in s)
    good = all(legs(s) % 2 == 0 for s, v in H.items() if v)
    for q, X in F.items(): good = good and all((legs(s) - (q - 6 + p) // 2) % 2 == 0 for s, v in X.items() if v)
    return good

z1, z2, z3, e, x, y = R6
def fields(rho, p, factor=1.):
    P = 2 / sqrt(1 - rho**2); al = sqrt((8 + 2 * rho) / (rho * (1 - rho**2))); mu = sqrt(2 / (1 - rho**2))
    c, W, V = rho * P, rho * al, rho * mu
    s, dl = (8 - 6 * rho) / (rho * al), sqrt(8 / rho); lx, ly = (s + dl) / 2, (s - dl) / 2
    t = al * W + mu * V + c * P; al *= factor
    br = {(x, y): {e: al}, (y, e): {x: lx}, (e, x): {y: ly}}
    if p == 5:
        br[(z1, z2)] = {z3: mu}
        return (Space(R6, br), 5, (e, z3), 1., form((c, (z2, x, y))),
                {1: form((P, (z1,))), 3: form((-W, (z1, z2, e)), (-V, (z3, x, y)))}, t, form((t, (z1, z2, x, y)))), lx * ly
    return (Space(R6, br), 4, (e,), 1., form((c, (z2, x, y)), (mu, (z1, z2, z3))),
            {2: form((P, (z1, z3)), (-V, (x, y))), 4: form((W, (z1, z2, z3, e)))}, t, form((t, (z1, z2, z3, x, y)))), lx * ly

ok = True
def check(text, good):
    global ok; ok = ok and good; print(('ok   ' if good else 'FAIL ') + text)

# 1. Example 24
for rho in (.5, .2, .9):
    for p in (5, 4):
        data, prod = fields(rho, p); err, M = residuals(*data)
        off = max(abs(M[a][b]) for a in R6 for b in R6 if a != b)
        dg = [M[a][a] for a in R6]
        good = err < 1e-9 and off < 1e-9 and max(abs(dg[i]) for i in (z1, z3, e)) < 1e-9 and abs(dg[z2] - 2) < 1e-9
        good = good and abs(dg[x] + dg[y] + 2) < 1e-9 and abs(dg[x] - dg[y]) > 1 and prod < 0 and parity(p, data[2], data[4], data[5])
        check('rho %.1f p = %d: flux and scalar equations %.0e; Ric - rhs along z1 z2 z3 e x y: %s' % (rho, p, err, ' '.join('%+.4f' % v for v in dg)), good)
        err, M = residuals(*fields(rho, p, 1.01)[0])
        check('   control, alpha one per cent larger: error %.2f, along e %.2f' % (err, M[e][e]), err > .05 and abs(M[e][e]) > .05)

# 2. two known solutions with p = 6: all equations hold; the two-form G = F_0 *F_4 + s F_2 of Theorem 22
l = 1 / sqrt(3.); cyc = ((0, 1, 2), (1, 2, 0), (2, 0, 1)); br = {}
for a, b, c in cyc:
    br[(b, c)] = {a: 1.}; br[(b + 3, c + 3)] = {a: 1 / 3.}
    br[(b, c + 3)] = {a + 3: 1.}; br[(c, b + 3)] = {a + 3: -1.}
H = form(*[(l, (b, c, a + 3)) for a, b, c in cyc], (-l, (3, 4, 5)))
F = {0: {(): l}, 2: form(*[(1 / 3., (a, a + 3)) for a in range(3)]), 4: form(*[(l, (b, c, b + 3, c + 3)) for a, b, c in cyc]), 6: form((-1., tuple(R6)))}
sp = Space(R6, br); err, M = residuals(sp, 6, (0, 1, 2), -2 / 3., H, F, 0., {})
s = sp.star(F[6])[()]; first = {k: l * v for k, v in sp.star(F[4]).items()}
G, wrong = size(add(first, F[2], s)), size(add(first, F[2], -s))
check('S^3 x S^3, Lambda = -2/3: errors %.0e and %.0e, G = %.0e' % (err, max(map(abs, sum(M, []))), G), err < 1e-9 and max(map(abs, sum(M, []))) < 1e-9 and G < 1e-9 and parity(6, (0, 1, 2), H, F))
check('   control, other sign of s: G = %.3f' % wrong, wrong > .1)
C, F0 = (.3, -.5, .9), .7
sp = Space(R6, {(b + 3, c + 3): {a: -C[a]} for a, b, c in cyc}); t = F0**2 + sum(v * v for v in C)
err, M = residuals(sp, 6, (0, 1, 2), 0., form((-F0, (3, 4, 5))), {0: {(): F0}, 2: form(*[(C[a], (a, a + 3)) for a in range(3)])}, t, form((t, (3, 4, 5))))
check('nilmanifold with O6-planes, Lambda = 0: errors %.0e and %.0e' % (err, max(map(abs, sum(M, [])))), err < 1e-9 and max(map(abs, sum(M, []))) < 1e-9)

# 3. X + 2Y > 0 (Theorem 22, Step 5): smallest value divided by the sum of the sizes of its terms; d = extra charge from anti-D6-branes
random.seed(1); low = {'Lambda = 1': 9., 'Lambda = 0': 9., 'control': 9.}; bound = 9.
for _ in range(20000):
    q = [random.lognormvariate(0, 1.5) for _ in range(3)]; om = [v / sum(q) for v in q]
    r = min(random.random() ** random.choice((1, .2, .05)), 1 - 1e-7); scale = random.lognormvariate(0, 2); k = [v * v * scale for v in q]
    D = [(1 + a) / r - 1 - a / (1 + r) for a in k]; u = [random.expovariate(1) for _ in range(3)]
    if random.random() < .5: j = random.randrange(3); u = [float(i == j) for i in range(3)]
    for name, La, d in (('Lambda = 1', 1., random.choice((0., random.lognormvariate(0, 2)))), ('Lambda = 0', 0., 1.), ('control', 1., 0.)):
        N = (10 + 4 * r) / (1 + r) * La + d
        if name == 'control': N = 0.4 * La                      # a net charge that is too small: the inequality must fail somewhere
        ph = [N * v / sum(u) / w for v, w in zip(u, D)]; F2 = (6 * La + sum(a * b for a, b in zip(k, ph))) / (1 - r * r)
        Q = [sqrt(a * F2) for a in k]; T = sum(Q); Phi = T * T / 2 - 2 * (Q[0]*Q[1] + Q[1]*Q[2] + Q[2]*Q[0]) + 12 * Q[0]*Q[1]*Q[2] / T
        a = [f / 2 * ((1 + 2 * o) * ((1 + m) ** 2 / r**2 - 1) - (4 - 2 * o) * m) for f, o, m in zip(ph, om, k)]
        low[name] = min(low[name], (sum(a) + Phi - 5 * La) / (sum(map(abs, a)) + abs(Phi) + 5 * La))
    for o, m, w in zip(om, k, D):                                # P_1 and its lower bound in (W8)
        b = 8. if o <= 1 / 6 else (1 / o - 2) ** 2 / 2; dl = (1 / r - 1) * (1 + m)
        P1 = ((1 + 2 * o) * ((1 + m) ** 2 / r**2 - 1) - (4 - 2 * o) * m) / 2 + b * m * m / (1 - r * r); lower = (1 + 2 * o) * dl + (3 * o - 1) * m + b * m * m / (2 * dl)
        bound = min(bound, lower / (dl + m), (P1 - lower) / (P1 + dl + m) + 1e-7)
check('X + 2Y, smallest normalised value: Lambda = 1: %.4f, Lambda = 0: %.4f; bound for P_1 holds: %s' % (low['Lambda = 1'], low['Lambda = 0'], bound > 0), low['Lambda = 1'] > 0 and low['Lambda = 0'] > 0 and bound > 0)
check('   control, net charge too small: %.4f' % low['control'], low['control'] < 0)

print('RESULT example 24: all equations hold but the stated components, X + 2Y is positive, the controls fail' if ok else 'SOMETHING IS WRONG')
sys.exit(0 if ok else 1)
