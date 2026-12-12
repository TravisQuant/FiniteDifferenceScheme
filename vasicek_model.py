# User-supplied assignment code; created with assistance from an AI tool.
# Original author stated that they reviewed, tested and understood the code.
# Organized into an importable script with a main guard.

import numpy as np

a, b, sigma, face_value = 0.5, 0.04, 0.01, 100.0
N_MC, requested_dt = 10_000, 0.005
rng = np.random.default_rng(12345)


def exact_price(T, r0):
    B = (1 - np.exp(-a*T)) / a
    A = sigma**2 / (2*a**2) * (T - (2/a)*(1-np.exp(-a*T))
                              + (1/(2*a))*(1-np.exp(-2*a*T)))
    return face_value * np.exp(-b*T-(r0-b)*B+A)


def simulate_bond_price(T, r0):
    N_time = round(T / requested_dt)
    dt = T / N_time
    payoff = np.zeros(N_MC)
    r = np.zeros(N_time + 1)
    for i in range(N_MC):
        r[0] = r0
        dW = np.sqrt(dt) * rng.standard_normal(N_time)
        integral = 0.0
        for j in range(N_time):
            r[j+1] = r[j] + a*(b-r[j])*dt + sigma*dW[j]
            integral += dt*r[j+1]
        payoff[i] = face_value * np.exp(-integral)
    price = np.mean(payoff)
    err = np.std(payoff, ddof=1) / np.sqrt(N_MC)
    return price, (price - 3*err, price + 3*err)


if __name__ == '__main__':
    print(f'N_MC={N_MC}, dt={requested_dt}')
    print('   T    r0     MC price      0.9973 confidence interval    Exact price')
    for T in [0.1, 0.5, 1.0]:
        for r0 in [0.01, 0.05, 0.10]:
            mc, ci = simulate_bond_price(T, r0)
            print(f'{T:5.2f}  {r0:5.2f}   {mc:10.4f}    [{ci[0]:9.4f}, {ci[1]:9.4f}]       {exact_price(T,r0):10.4f}')
