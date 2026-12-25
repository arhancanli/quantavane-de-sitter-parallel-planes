"""tori.py: formulas behind Theorem 13, Lemma 14 and Theorem 15.
(a) Lemma 14 at random fluxes, several plane directions that are not adapted to F, varying A and phi; exact arithmetic.
(b) The formula for lap(log|xi| - log rho) in the proof of Theorem 13, on a T^2 bundle with varying area and curvature
    that depends on four coordinates; the Ricci tensor comes from finite differences of the metric.
(c) A T-duality along one isometry (used for Theorem 15 in version 4.0, no longer needed): lap f from the p = 5 equations on slices T^5 against the right-hand side
    of Lemma 14 for the T-dual p = 4 fields; exact arithmetic. This tests the duality rules with sources."""
import itertools as it, math, random
from fractions import Fraction as Q
import numpy as np
R = random.Random(20261225)
half = lambda x: Q(x)/2                      # keeps an integer zero exact
rq = lambda: Q(R.randint(-5, 5), R.randint(1, 3))

# forms: dictionaries from increasing tuples to numbers, orthonormal frame 0..5
def sq(a): return sum(v*v for v in a.values())
def ins(u, a):                                   # contraction with the vector u
    out = {}
    for I, v in a.items():
        for s, i in enumerate(I):
            if u[i]: J = I[:s]+I[s+1:]; out[J] = out.get(J, 0)+(-1)**s*u[i]*v
    return out
def dot(a, b): return sum(v*b.get(I, 0) for I, v in a.items())
def unit(i): return [1 if j == i else 0 for j in range(6)]
def add(*fs):
    out = {}
    for c, f in fs:
        for I, v in f.items(): out[I] = out.get(I, 0)+c*v
    return out
def wedge0(a):                                   # e^0 ^ a for a form a without the index 0
    return {(0,)+I: v for I, v in a.items()}

def rotation():                                  # rational orthogonal matrix (reflections)
    M = [[Q(int(i == j)) for j in range(6)] for i in range(6)]
    for _ in range(4):
        w = [Q(R.randint(-2, 2)) for _ in range(6)]; n = sum(x*x for x in w)
        if n: M = [[M[i][j]-2*w[i]*sum(w[k]*M[k][j] for k in range(6))/n for j in range(6)] for i in range(6)]
    return M

def lemma14(n, wrong=False):
    M = rotation(); F, N = M[:n], M[n:]          # orthonormal bases of F and of its complement
    p = R.choice([4, 5, 6]); par = p % 2
    H = {I: rq() for I in it.combinations(range(6), 3)}
    E = {q: {I: rq() for I in it.combinations(range(6), q)} for q in range(par, 7, 2)}
    src = [(rq(), rotation()[:p-3]) for _ in range(3)]
    La, t, E2 = rq(), sum(s[0] for s in src), sum(sq(e) for e in E.values())
    LA = (4*La-t+E2)/4; Lp = (-2*sq(H)+sum((5-q)*sq(e) for q, e in E.items())-(p-3)*t)/4
    par2 = lambda P, X: sum(sum(a*b for a, b in zip(Y, X))**2 for Y in P)
    ric = lambda X: half(sq(ins(X, H))+sum(sq(ins(X, e)) for e in E.values())+sum(s*par2(P, X) for s, P in src)-(t+E2)/2)
    legs = lambda a: sum(sq(ins(X, a)) for X in N)          # sum of n_b |component|^2
    rhs = n*La+half(legs(H)-sq(H)+sum((n-5)*sq(e)+legs(e) for e in E.values())+sum(s*par2(P, X) for s, P in src for X in N))
    if wrong: rhs += half(sq(E[2-par]))
    return -sum(ric(X) for X in F)+n*LA-2*Lp == rhs
okA = all(lemma14(n) for n in range(1, 7) for _ in range(4)); ctA = any(lemma14(n, True) for n in range(1, 7))
print("(a) Lemma 14 exact for n = 1 to 6:", okA, "; with one changed coefficient:", ctA)

# ---------------------------------------------------------------- (b)
# coordinates z1 z2 c y1 y2 y3; g = h(dz+A)(dz+A) + a2 dc^2 + g3(dy,dy); xi = dc is harmonic; A^a = f^a(y) dc, so dA^a ^ xi = 0
def met(X):
    c, y = X[2], X[3:]
    h = np.array([[2+.3*math.sin(c)+.2*y[0], .3*math.cos(c)*y[1]], [.3*math.cos(c)*y[1], 1.5+.4*c*y[2]]])
    g3 = np.array([[1.4+.2*math.sin(c+y[1]), .1*c, 0], [.1*c, 1.2+.3*c*y[0], .2*y[2]], [0, .2*y[2], 1.1+.1*math.cos(2*c)]])
    a2 = np.linalg.det(h)*np.linalg.det(g3)*math.exp(-.3*y[0]-.2*y[1]*y[2])
    A = np.array([[y[0]+.3*y[1]**2, 0, 0, 0], [.5*y[2]*y[1], 0, 0, 0]])
    T = np.hstack([np.eye(2), A]); g = T.T@h@T; g[2, 2] += a2; g[3:, 3:] += g3
    return g
def D(f, X, h=2e-3):
    out = []
    for i in range(6):
        e = np.zeros(6); e[i] = h
        out.append((f(X-2*e)-8*f(X-e)+8*f(X+e)-f(X+2*e))/(12*h))
    return np.array(out)
def gam(X):
    d = D(met, X)
    return .5*np.einsum('kl,ijl->kij', np.linalg.inv(met(X)), d+np.einsum('jil->ijl', d)-np.einsum('lij->ijl', d))
def partb(X0):
    g = met(X0); gi = np.linalg.inv(g); G = gam(X0); dG = D(gam, X0, 4e-3)
    Ric = np.einsum('kkij->ij', dG)-np.einsum('ikkj->ij', dG)+np.einsum('kkl,lij->ij', G, G)-np.einsum('kil,lkj->ij', G, G)
    dens = lambda X: math.sqrt(np.linalg.det(met(X)))
    lap = lambda f: np.trace(D(lambda X: dens(X)*(np.linalg.inv(met(X))@D(f, X)), X0, 4e-3))/dens(X0)
    lF = lambda X: .5*math.log(np.linalg.inv(met(X))[2, 2]); lr = lambda X: .5*math.log(np.linalg.det(met(X)[:2, :2]))
    F0 = math.exp(lF(X0)); w = np.eye(6)[2]; n = gi@w/F0; T = -np.einsum('kij,k->ij', G, w)      # T = nabla xi
    Pp = np.zeros((6, 6)); Pp[:2, :2] = np.linalg.inv(g[:2, :2]); Pq = gi-Pp-np.outer(n, n)
    N, Rr = n@D(lF, X0), n@D(lr, X0)
    b1 = np.einsum('ij,kl,ik,jl', Pp, Pp, T, T)/F0**2; b2 = np.einsum('ij,kl,ik,jl', Pq, Pq, T, T)/F0**2
    main = np.einsum('ij,ij', Pp, Ric)+n@Ric@n
    df = D(lambda X: lF(X)-lr(X), X0); l = lap(lambda X: lF(X)-lr(X))
    bound = l+df@gi@df-main-(N*N/3-4*N*Rr/3+11*Rr*Rr/6)
    ok = b1 >= Rr**2/2-1e-9 and b2 >= (N+Rr)**2/3-1e-9 and bound >= -1e-7
    return abs(np.einsum('ij,ij', gi, T)), abs(l-(main-N*N+b1+b2)), ok, N*N
pts = [np.array([0, 0, .3, .2, -.4, .35]), np.array([0, 0, -.5, .3, .25, -.6]), np.array([0, 0, .8, -.35, .5, .4])]
res = [partb(X) for X in pts]
errB = max(max(r[0], r[1]) for r in res); okB = errB < 1e-7 and all(r[2] for r in res); ctB = min(r[3] for r in res) > 1e-5         # control: clearly above the error
print("(b) error of the formula %.1e, bounds hold: %s; without the term -N^2 the error is at least %.1e" % (errB, all(r[2] for r in res), min(r[3] for r in res)))

# ---------------------------------------------------------------- (c)
# slice directions 0..4, 5 = r; planes along K = k0 e_0 and e = e_1; b along e_2
def partc(sgn=(1, 1, 1, 1)):
    s2, s4, sH, sJ = sgn
    F1 = {(2,): rq(), (5,): rq()}
    F3 = {(i, j, 5): rq() for i in (0, 1) for j in (2, 3, 4)}; F3.update({(i, 2, j): rq() for i in (0, 1) for j in (3, 4)}); F3[(1, 3, 4)] = rq()
    F5 = {(0, 1)+J: rq() for J in it.combinations((2, 3, 4, 5), 3)}
    H = {(2, 3, 4): rq(), (0, 1, 5): rq()}; H.update({J+(5,): rq() for J in it.combinations((2, 3, 4), 2)})
    La = (sq(F1)-sq(H)-sq(F5))/4; t = 8*La+sq(H)+sq(F3)+2*sq(F5); E2 = sq(F1)+sq(F3)+sq(F5)
    V = [H, F1, F3, F5]; e = [unit(i) for i in range(6)]
    Ric = [[half(sum(dot(ins(e[i], a), ins(e[j], a)) for a in V))+(t/2 if i == j < 2 else 0)-((t+E2)/4 if i == j else 0) for j in range(5)] for i in range(5)]
    L = [[0]*5 for _ in range(5)]                # half the r-derivative of the metric
    for i in range(5):
        for j in range(i+1): L[i][j] = L[j][i] = rq()
    k0 = Q(R.randint(1, 5), R.randint(1, 3)); s = [Q(0)]+[rq() for _ in range(4)]
    r5 = range(5); c2 = lambda i, j: ins(e[j], ins(e[i], ins(e[5], H))).get((), 0)                # H(d_r, e_i, e_j)
    J = lambda i, j: dot(ins(e[j], ins(e[i], F3)), F1)+dot(ins(e[j], ins(e[i], F5)), F3)            # source of the H equation
    # s' = sigma with sigma_j = H(d_r, K, e_j); (v sigma)'/v from the H equation, which is (v H^{rij})' = sJ v J^{ij}
    sig = [k0*c2(0, j) for j in r5]
    tau = [k0*(sJ*J(0, j)+2*sum(L[0][m]*c2(m, j)+c2(0, m)*L[m][j] for m in r5)) for j in r5]
    B = lambda x, M, y: sum(x[i]*M[i][j]*y[j] for i in r5 for j in r5); d5 = lambda x, y: sum(a*b for a, b in zip(x, y))
    Ls = [sum(L[i][j]*s[j] for j in r5) for i in r5]; L0 = [L[i][0] for i in r5]
    Y = k0*k0+d5(s, s); dY = 2*k0*k0*L[0][0]-2*B(s, L, s)+2*d5(sig, s)
    lapY = 4*k0*k0*d5(L0, L0)-2*k0*k0*Ric[0][0]+2*B(s, Ric, s)+4*d5(Ls, Ls)-8*B(s, L, sig)+2*d5(s, tau)+2*d5(sig, sig)
    lapf = -sum(Ric[i][i] for i in r5)+(lapY/Y-dY*dY/Y**2)/2
    # dual p = 4 fields, frame e_0* (dual circle), e_1..e_5
    no0 = lambda a: {I: v for I, v in a.items() if 0 not in I}
    F2d = add((1, ins(e[0], F3)), (s2, wedge0(F1))); F4d = add((1, ins(e[0], F5)), (s4, wedge0(no0(F3))))
    Hd = add((1, no0(H)), (sH, wedge0({(j, 5): 2*L[0][j] for j in range(1, 5)})))
    Ld = [row[:] for row in L]; Ld[0][0] = -L[0][0]
    for j in range(1, 5): Ld[0][j] = Ld[j][0] = half(c2(0, j))
    u = [k0]+[-x for x in s[1:]]                 # sqrt(Y) times the unit covector lambda'
    legs = lambda a: sq(ins(u+[0], a))/Y+sq(ins(e[5], a))
    Lu = [sum(Ld[i][j]*u[j] for j in r5) for i in r5]; shape = 2*(d5(Lu, Lu)/Y-d5(Lu, u)**2/Y**2)
    rhs = 4*La+half(sum(legs(a)-sq(a) for a in (Hd, F2d, F4d)))+t*u[1]**2/Y/2+shape
    return lapf == rhs
if __name__ == "__main__":
    good = [g for g in it.product((1, -1), repeat=4) if all(partc(g) for _ in range(3))]
    print("(c) sign choices for which the identity holds:", good, "of 16")
    okC = len(good) > 0 and all(partc(good[0]) for _ in range(40)); ctC = len(good) == 16
    print("    exact at 40 further points with the first of them:", okC)
    if okA and not ctA and okB and ctB and okC and not ctC: print("RESULT tori: Lemma 14 and the dual formula hold exactly, error in (b) below 1e-7, the controls fail")
    else: raise SystemExit("FAILED")
