import time
import numpy as np
import tPW.tpw as tpw
import tPW.pwcb.pwcb as pwcb


c = (0.0, -1.0, 3.5)
Zn = 1.0
Nkx = 4
Nky = 2
Nkz = 3

kxlim = (-0.8, 0.8)
kylim = (-0.8, 0.8)
kzlim = (-3.0, 3.0)
kxvec = np.linspace(kxlim[0], kxlim[1], Nkx)
kyvec = np.linspace(kylim[0], kylim[1], Nky)
kzvec = np.linspace(kzlim[0], kzlim[1], Nkz)
#pw_k = tpw.assemble_ks(kxvec, kyvec, kzvec)
w = 10.0
xlim = (-800.0, 800.0)
ylim = (-800.0, 800.0)
zlim = (-1000.0, 1000.0)
Napp = 10

nfactor = \
    (xlim[1] - xlim[0] + 2*w) * \
    (ylim[1] - ylim[0] + 2*w) * \
    (zlim[1] - zlim[0] + 2*w)

vnuc = tpw.get_vnuc_tpw_ctr(Zn, c, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, Napp, nfactor=nfactor)
Nks = (Nkx, Nky, Nkz)
qint = (kxvec[1]-kxvec[0],
        kyvec[1]-kyvec[0],
        kzvec[1]-kzvec[0])
nM = (2*Nkx, 2*Nky, 2*Nkz)
#Cr = pwcb.calc_vnuc_circulant_ts(Zn, c, Nks, qint, nM, w, xlim, ylim, zlim, nfactor=nfactor,
#                                 rtol=1E-16, atol=1E-16)
Cr = pwcb.calc_vnuc_circulant(Zn, c, Nks, qint, nM, w, xlim, ylim, zlim, Napp, nfactor=nfactor)
#^^ The Chebyshev version (pwcb.calc_vnuc_circulant) may be less accurate then pwcb.calc_vnuc_circulant_ts
# but it retains the Toeplitz structure better than the tanhsinh version (pwcb.calc_vnuc_circulant_ts).

ncol = 50
matin = np.random.rand(Nkx*Nky*Nkz,ncol) + 1j * np.random.rand(Nkx*Nky*Nkz,ncol)
matin2 = np.random.rand(Nkx*Nky*Nkz,ncol) + 1j * np.random.rand(Nkx*Nky*Nkz,ncol)

time0 = time.time()
matout_ref = vnuc @ matin
prod1_ref = np.conj(matin.T) @ matout_ref
prod2_ref = np.conj(matin2.T) @ matout_ref
print('\nElapsed time for direct matvec = %.3f s' % (time.time() - time0), flush=True)
print(f'Frobenius norm of x.H V x (direct method) = {np.linalg.norm(prod1_ref):.8e}')
print(f'Frobenius norm of y.H V x (direct method) = {np.linalg.norm(prod2_ref):.8e}')

time0 = time.time()
matout = pwcb.matvec_3d_toeplitz(Cr, matin, Nks)
prod1 = np.conj(matin.T) @ matout
prod2 = np.conj(matin2.T) @ matout
print('\nElapsed time for BCCB matvec = %.3f s' % (time.time() - time0), flush=True)
print(f'Frobenius norm of x.H V x (BCCB method) = {np.linalg.norm(prod1):.8e}')
print(f'Frobenius norm of y.H V x (BCCB method) = {np.linalg.norm(prod2):.8e}')

print(f'\nMax error of real part = {np.max(np.abs(matout.real - matout_ref.real)):.5e}')
print(f'Max error of imag part = {np.max(np.abs(matout.imag - matout_ref.imag)):.5e}')
idmax_re = np.unravel_index(np.argmax(np.abs(matout.real - matout_ref.real)), matout.shape)
idmax_im = np.unravel_index(np.argmax(np.abs(matout.imag - matout_ref.imag)), matout.shape)
print(f'Real parts of matout and matout_ref at max real part error = {matout.real[idmax_re]:.10e}  {matout_ref.real[idmax_re]:.10e}')
print(f'Imag parts of matout and matout_ref at max imag part error = {matout.imag[idmax_im]:.10e}  {matout_ref.imag[idmax_im]:.10e}')


#print(Cr[0,0,:])
#print( np.hstack((vnuc[0:Nkz,0], vnuc[0,Nkz-1:0:-1])) )
