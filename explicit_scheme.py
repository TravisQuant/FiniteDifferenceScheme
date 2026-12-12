# AI adaptation of course reference Assignment1_solutions.zip/check_explicit.py.
# Retains the course boundary conditions, which approximate the CIR PDE.
import numpy as np
from cir_model import bond_exact_price


def explicit_scheme(r0,T,sigma=.2,k=.8,theta=.05,M=10000,N=250,r_max=1.):
    dr = r_max/N
    dt = T/M
    grid = np.linspace(0,r_max,N+1)
    ri = grid[1:-1]
    a = dt*(-k*(theta-ri)/(2*dr)+.5*sigma**2*ri/dr**2)
    b = 1-dt*(sigma**2*ri/dr**2+ri)
    c = dt*(k*(theta-ri)/(2*dr)+.5*sigma**2*ri/dr**2)
    if min(b)<0:
        raise ValueError('Increase M for explicit time-step stability.')
    f = np.full(N+1,100.)
    for _ in range(M):
        f[1:-1] = a*f[:-2]+b*f[1:-1]+c*f[2:]
        f[0],f[-1] = 100.,0.
    return np.interp(r0,grid,f)


if __name__ == '__main__':
    print('Numerical:',explicit_scheme(.05,.5),'Exact:',bond_exact_price(.05,.5))
