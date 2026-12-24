"""Exact computation of the quadratic form in the gradients that is left in the averaged identity, written down separately from identity.py,
of the 3 x 3 determinants for the conformal Laplacian, and the behaviour of the boundary term in a model with one coordinate (floating point).
usage: python3 quadratic_form.py [wrong]   (wrong: one coefficient is changed; the terms with grad A then do not cancel)"""
import sys, math
from fractions import Fraction as Q
WRONG=len(sys.argv)>1 and sys.argv[1]=="wrong"
want={1:(Q(13,16),Q(13,16),Q(-3,8)),2:(Q(4,3),Q(1,2),Q(-1)),3:(Q(19,8),Q(17,24),Q(-9,4)),4:(Q(11,2),Q(7,4),Q(-6))}
ok=True
for m in (1,2,3,4):                       # m = p-3; variables (A, phi, l)
    n=6-m; a=(4,-1,1); phi=(0,1,0); l=(0,0,1); A=(1,0,0); s=(10,-5,4 if WRONG else 3); g=(4,-2,1); h=(2,1,0); lpsi=(6,Q(-5,2),Q(3,2))
    M=[[Q(0)]*3 for _ in range(3)]
    # minus the form Q(A,phi,l) that stands next to scal: conformal term, two integrations by parts, product of gradients, fibres, 4|dA|^2, square of T
    for c,u,v in ((Q(-(n-2),4*(n-1)),s,s),(Q(2),lpsi,a),(Q(-1),h,g),(Q(1,m),l,l),(Q(4),A,A),(Q(-3,2),a,a)):
        for i in range(3):
            for j in range(3): M[i][j]+=c*(Q(u[i])*Q(v[j])+Q(u[j])*Q(v[i]))/2
    B=[[1,0,0],[m,1,0],[m,0,1]]           # (A,phi,l) = B (A,F,G)
    N=[[sum(B[k][i]*M[k][r]*B[r][j] for k in range(3) for r in range(3)) for j in range(3)] for i in range(3)]
    f=(N[1][1],N[2][2],2*N[1][2]); good=N[0]==[0,0,0] and f==want[m] and 4*f[0]*f[1]>f[2]**2; ok&=good
    print("p",m+3,"terms with grad A:",[str(x) for x in N[0]],"|F|^2, |G|^2, F.G:",*[str(x) for x in f],"positive definite:",4*f[0]*f[1]>f[2]**2)
for p,d in ((4,Q(4,9)),(5,Q(1,3)),(6,Q(4,9))):
    n,m=9-p,p-3; cn=Q(4*(n-1),n-2); M=[[Q(4,3),Q(-1,2),Q(5,3)],[Q(-1,2),Q(1,m),Q(-1)],[Q(5,3),Q(-1),cn-Q(8,3)]]
    d2=M[0][0]*M[1][1]-M[0][1]**2
    d3=M[0][0]*(M[1][1]*M[2][2]-M[1][2]**2)-M[0][1]*(M[0][1]*M[2][2]-M[1][2]*M[0][2])+M[0][2]*(M[0][1]*M[1][2]-M[1][1]*M[0][2])
    print("p",p,"minors of the 3 x 3 form:",M[0][0],d2,d3); ok&=d2>0 and d3==d
# model: x = 0 is the edge of the region, exp(4A-phi+l) = sqrt(k)/sinh(sqrt(k) x), phi - mA and l - mA linear in x
for p,k,f,g in ((4,1.,0.,0.),(5,1.,.7,-.4),(6,2.,-1.,.5)):
    def fl(x):
        la=math.log(math.sqrt(k)/math.sinh(math.sqrt(k)*x)); A=(la+f*x-g*x)/4
        return math.exp(-2*A)*math.exp((f-g)*x/2)*k/(2*math.cosh(math.sqrt(k)*x/2)**2)
    v=[fl(x) for x in (1e-6,1e-4,1e-2)]; r=v[1]/v[0]; ok&=abs(r-10)<1e-2
    print("model p",p,"boundary term at x = 1e-6, 1e-4, 1e-2:",*["%.2e"%x for x in v],"(ratio of the first two %.4f, x^(1/2) gives 10)"%r)
if WRONG: print("RESULT form control: the terms with grad A do not cancel, as it must be" if not ok else "RESULT form control FAIL")
else: print("RESULT form is as stated and positive definite for p = 4 to 7" if ok else "RESULT form FAIL")
sys.exit(0 if ok!=WRONG else 1)
