"""The remark on the condition at the ends (Section 13): fields without sources between two singular ends. Floating point.
g = dr^2 + e^{2 al}(dy1^2 + dy2^2 + dy3^2) + e^{2 ga}(dy4^2 + dy5^2), F_0 = 1, F_2 = f dy4 dy5, H = h dr dy4 dy5, A(r), phi(r).
Variable s with dr = u ds, u = e^{4A - 2phi + 3al + 2ga}; momentum P = u h e^{-4ga}. The start s = 0 is a point of reflection
symmetry: A = phi = al = ga = f = 0, the slopes of A, phi, al, ga are 0, and the r-r equation gives P^2 = 1 - 8 Lambda there.
The fields are integrated with the Runge-Kutta rule of order four until x = 4A - phi + 3al = 12. At points on the way the
ten-dimensional Einstein equations and the dilaton equation are formed from the Ricci tensor of the full metric.
The solutions are NOT solutions with O6-planes in the sense of the paper: the slope u f_5' at the ends is not zero.
Control: the same equations with Lambda changed by one per cent must fail."""
import math, sys

def rhs(Y, La):
    A, f, a, g, F, P = Y[:6]
    X = La*math.exp(6*A - 4*f + 6*a + 4*g); T0 = math.exp(8*A - 2*f + 6*a + 4*g)
    T2 = F*F*math.exp(8*A - 2*f + 6*a); T3 = P*P*math.exp(4*g)
    return (Y[6], Y[7], Y[8], Y[9], P*math.exp(4*g), F*math.exp(8*A - 2*f + 6*a),
            X + (T0 + T2)/4, (5*T0 + 3*T2 - 2*T3)/4, (T0 + T2)/4, (T0 - T2)/4 - T3/2, 5*X)   # last entry: slope of f_5 as an integral

def residual(Y, La, Lc):
    """largest relative residual of the four Einstein equations and the dilaton equation at one point; Lc = Lambda used in them"""
    A, f, a, g, F, P = Y[:6]; D = rhs(Y, La); u = math.exp(4*A - 2*f + 3*a + 2*g); lu = 4*Y[6] - 2*Y[7] + 3*Y[8] + 2*Y[9]
    A1, f1, a1, g1 = (y/u for y in Y[6:10]); A2, f2, a2, g2 = ((d - lu*y)/u**2 for d, y in zip(D[6:10], Y[6:10]))
    E0, E2, H = math.exp(2*f), F*F*math.exp(2*f - 4*g), (P*math.exp(2*g)/u)**2; S = 4*A1 + 3*a1 + 2*g1; E = (E0 + E2)/4
    R4 = (Lc*math.exp(-2*A), -A2, -A1*S); Ra = (-a2, -a1*S); Rg = (-g2, -g1*S)      # Ricci tensor in an orthonormal frame
    Rr = (-4*A2 - 3*a2 - 2*g2, -4*A1**2 - 3*a1**2 - 2*g1**2)
    rows = [R4 + (2*A1*f1, E), Ra + (2*a1*f1, E), Rg + (2*g1*f1, E, -H/2, -E2/2), Rr + (2*f2, E, -H/2)]
    rows.append(tuple(4*x for x in R4) + tuple(3*x for x in Ra) + tuple(2*x for x in Rg) + Rr + (4*f2, 4*f1*S, -4*f1**2, -H/2))
    return max(abs(sum(r))/sum(abs(x) for x in r) for r in rows)

ok = True
for La in (0.02, 0.05, 0.1):
    Y = [0.0]*5 + [math.sqrt(1 - 8*La)] + [0.0]*5; s = dist = 0.0; k = 0; worst = 0.0; low = 9.0
    while 4*Y[0] - Y[1] + 3*Y[2] < 12:
        if k % 200 == 0:
            worst = max(worst, residual(Y, La, La)); low = min(low, residual(Y, La, 1.01*La)) if k < 400 else low
        h = 0.002/(1 + abs(4*Y[6] - Y[7] + 3*Y[8])); u0 = math.exp(4*Y[0] - 2*Y[1] + 3*Y[2] + 2*Y[3])
        k1 = rhs(Y, La); k2 = rhs([y + h/2*d for y, d in zip(Y, k1)], La); k3 = rhs([y + h/2*d for y, d in zip(Y, k2)], La)
        k4 = rhs([y + h*d for y, d in zip(Y, k3)], La)
        Y = [y + h/6*(a + 2*b + 2*c + d) for y, a, b, c, d in zip(Y, k1, k2, k3, k4)]; s += h; k += 1
        dist += h/2*(u0 + math.exp(4*Y[0] - 2*Y[1] + 3*Y[2] + 2*Y[3]))
    slope = 5*Y[6] - 2*Y[7] + 3*Y[8] + 2*Y[9]; err = abs(slope - Y[10])/slope
    print('Lambda %.2f: %d steps, s at the end %.4f, distance %.4f, e^phi %.1e, u f_5\' = %.5f (integral of 5 Lambda u e^{-2A} dr: difference %.0e); largest residual %.1e, control %.1e'
          % (La, k, s, dist, math.exp(Y[1]), slope, err, worst, low))
    ok = ok and worst < 1e-7 and low > 1e-4 and slope > 0.01 and err < 1e-7
print('RESULT ends: all equations hold between the ends, the slopes at the ends are not zero, the control fails' if ok else 'FAILED'); sys.exit(0 if ok else 1)
