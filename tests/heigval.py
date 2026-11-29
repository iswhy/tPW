import numpy as np
import scipy
from pyscf import gto
import tPW.tpw as tpw


mol = gto.M(
    atom = \
    '''
    H  0.000000  0.000000  0.000000
    ''',
    basis = 'unc-cc-pvqz',
    charge = 0,
    spin = 1  # = 2S = spin_up - spin_down
)


Nkx = 11
Nky = 11
Nkz = 11

kxlim = (-0.8, 0.8)
kylim = (-0.8, 0.8)
kzlim = (-0.8, 0.8)
kxvec = np.linspace(kxlim[0], kxlim[1], Nkx)
kyvec = np.linspace(kylim[0], kylim[1], Nky)
kzvec = np.linspace(kzlim[0], kzlim[1], Nkz)
pw_k = tpw.assemble_ks(kxvec, kyvec, kzvec)

wall = 800.0
xlim = (-wall, wall)
ylim = (-wall, wall)
zlim = (-wall, wall)
w = 100.0


S = mol.intor('int1e_ovlp_sph')
T = mol.intor('int1e_kin_sph')
V = mol.intor('int1e_nuc_sph')
H = T + V
egval, mo = scipy.linalg.eigh(H, S)
#nmo = mo.shape[1]
#np.save('cf_mo', mo)

for i, erg in enumerate(egval):
    erg_ex = -mol.atom_charge(0)**2 / 2 / (i+1)**2
    print(f'  {i:4d}  {erg:14.8f}  {erg_ex:14.8f}')



S = tpw.get_ovlp(mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, cf=mo)
T = tpw.get_kin(mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, cf=mo)
V = tpw.get_vnuc(mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, cf=mo, Napp=10)


H = T + V
egval, mo = scipy.linalg.eigh(H, S)
#nmo = mo.shape[1]
#np.save('cf_mo', mo)
for i, erg in enumerate(egval):
    erg_ex = -mol.atom_charge(0)**2 / 2 / (i+1)**2
    print(f'  {i:4d}  {erg:14.8f}  {erg_ex:14.8f}')
 



#nsv = 500
#verb = 1


#print('Number of threads = ', os.environ.get("SLURM_CPUS_PER_TASK",'Slurm threads information not available'), flush=True)


#thistime = time.time()
#sv, d_eff, e_eff = tpw.get_effective_tpw_mv(mol, nsv, cf, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, max_order=15, tol=1E-10)
#cf_eff = np.vstack((e_eff, d_eff))
#np.save('cf_eff', cf_eff)
#np.save('sv', sv)
#print('Elapsed time for calculating effective tPWs using matvec algorithm = %.3f s' % (time.time() - thistime), flush=True)
