# AI adaptation of course reference assignment2_solutions.zip/check_CN.py.
# Uses a sparse tridiagonal solve rather than a dense inverse.
import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import factorized
from cir_model import bond_exact_price


def CN_scheme(r0,T,sigma=.2,k=.8,theta=.05,M=1000,N=600,r_max=1.):
    dt,dr = T/M,r_max/N
    grid = np.linspace(0,r_max,N+1)
    ri = grid[1:-1]
    lo = -.5*k*(theta-ri)/dr+.5*sigma**2*ri/dr**2
    hi = .5*k*(theta-ri)/dr+.5*sigma**2*ri/dr**2
    mid = -sigma**2*ri/dr**2-ri
    L = diags([lo[1:],mid,hi[:-1]],[-1,0,1],format='csc')
    I = eye(N-1,format='csc')
    solve = factorized(I-dt/2*L)
    R = I+dt/2*L
    f = np.full(N-1,100.)
    boundary = np.zeros(N-1)
    boundary[0] = dt*lo[0]*100
    for _ in range(M):
        f = solve(R@f+boundary)
    return np.interp(r0,grid,np.r_[100.,f,0.])


if __name__ == '__main__':
    print('Numerical:',CN_scheme(.05,.1),'Exact:',bond_exact_price(.05,.1))
