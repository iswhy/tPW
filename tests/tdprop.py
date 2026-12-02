import os, time
import numpy as np
import tPW.tpw as tpw
tpw.set_algo('xn')
import tPW.tools.tools as tools
import tPW.tdprop.tdprop as tdprop
from pyscf import scf, gto, ao2mo
import scipy


Nkx = 6
Nky = 6
Nkz = 9

kxlim = (-0.8, 0.8)
kylim = (-0.8, 0.8)
kzlim = (-3.0, 3.0)
kxvec = np.linspace(kxlim[0], kxlim[1], Nkx)
kyvec = np.linspace(kylim[0], kylim[1], Nky)
kzvec = np.linspace(kzlim[0], kzlim[1], Nkz)
pw_k = tpw.assemble_ks(kxvec, kyvec, kzvec)

wall = 800.0
xlim = (-wall, wall)
ylim = (-wall, wall)
zlim = (-wall, wall)
w = 100.0

nsv = 100
verb = 1


lmax = 1
nao = 50
alpha_min = 1.0e-4
alpha_max = 1.0e4
alpha_et = tools.even_tempered_exp(n_basis=nao, alpha_min=alpha_min, alpha_max=alpha_max)
#p_alphas = even_tempered_exponents(n_basis=24, alpha_min=1.0e-3, alpha_max=1.0e3)
bas_1e = []
for l in range(lmax+1):
    bas_1e += [[l, [float(a), 1.0]] for a in alpha_et]

mol = gto.M(
    atom = '''H  0.0  0.0  0.0''',
    basis = {'H': bas_1e},
    charge = 0,
    spin = 1  # = 2S = spin_up - spin_down
)
S = mol.intor('int1e_ovlp_sph')
T = mol.intor('int1e_kin_sph')
V = mol.intor('int1e_nuc_sph')
H = T + V
egval, cf_mo = scipy.linalg.eigh(H, S)
nmo = cf_mo.shape[1]
print('H0 = ', (cf_mo.T @ H @ cf_mo)[:nmo,:nmo])

print("mol.nao = ", mol.nao)
print("eigenvalues = ", egval)


sv, d_eff, e_eff = tpw.get_effective_tpw_mv(mol, nsv, cf_mo, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, max_order=15, tol=1E-10)
cf_eff = np.vstack((e_eff, d_eff))
print('sv = ', sv)

cf_mo_ = np.zeros((cf_eff.shape[0], nmo), dtype=complex)
cf_mo_[:nmo,:] = np.eye(nmo, dtype=complex)
cf_b = np.hstack((cf_mo_, cf_eff))
#cf_b = cf_mo_

S = tpw.get_ovlp(mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, cf=cf_mo)
mo_epw_ovlp = cf_mo_.conj().T @ S @ cf_eff
print(np.linalg.norm(mo_epw_ovlp, ord='fro'))

tdprop.evolve(mol, cf_mo, cf_b, kxvec, kyvec, kzvec, xlim, ylim, zlim, w)
