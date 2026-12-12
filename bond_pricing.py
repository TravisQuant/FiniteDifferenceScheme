# AI-created comparison runner for the supplied course tasks.
from cir_model import bond_exact_price, simulate_bond_price
from explicit_scheme import explicit_scheme
from crank_nicolson import CN_scheme

if __name__ == '__main__':
    print('T    r0      Exact      Explicit   CN         MC')
    for T in [.1,.5,1.]:
        for r0 in [.01,.05,.1]:
            exact=bond_exact_price(r0,T)
            mc,ci=simulate_bond_price(T,r0)
            print(f'{T:.1f}  {r0:.2f}  {exact:10.5f} {explicit_scheme(r0,T):10.5f} {CN_scheme(r0,T):10.5f} {mc:10.5f}  CI={ci}')
