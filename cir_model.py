# AI adaptation of course reference assignment3_solutions.zip/Q2.py.
# Uses the supplied absolute-value Euler scheme and right Riemann sum.
import numpy as np


def bond_exact_price(r,T,sigma=.2,k=.8,theta=.05):
    gamma = np.sqrt(k*k+2*sigma*sigma)
    denom = (k+gamma)*np.expm1(gamma*T)+2*gamma
    A = (2*gamma*np.exp(.5*(k+gamma)*T)/denom)**(2*k*theta/sigma**2)
    B = 2*np.expm1(gamma*T)/denom
    return 100*A*np.exp(-B*r)


def simulate_bond_price(T,r0,n=100_000,steps=100,seed=42,k=.8,theta=.05,sigma=.2):
    rng = np.random.default_rng(seed)
    dt = T/steps
    rates = np.full(n,r0,dtype=float)
    integral = np.zeros(n)
    for _ in range(steps):
        rates = np.abs(rates+k*(theta-rates)*dt+sigma*np.sqrt(rates*dt)*rng.standard_normal(n))
        integral += dt*rates
    payoff = 100*np.exp(-integral)
    price = payoff.mean()
    se = payoff.std(ddof=1)/np.sqrt(n)
    return price,(price-3*se,price+3*se)


if __name__ == '__main__':
    for T in [.1,.5,1.]:
        for r0 in [.01,.05,.1]:
            print(T,r0,simulate_bond_price(T,r0),bond_exact_price(r0,T))
