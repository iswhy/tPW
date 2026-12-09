import time
import numpy as np
import scipy
import tPW.tpw as tpw
import tPW.pwcb.pwcb as pwcb
from tPW.constants import LSPEED, NM2BOHR, FS2AU, PERMITVY, VPM2AU


#=============================================================
def step_lanczos(H, vin, dt, tol=1E-6, m=10):

    '''
    tol:
      Error tolerance to terminate Lanczos iteration.
    m:
      Max order, the actual order can be less or equal to m.
    '''
    
    vin = np.ravel(vin)
    
    alpha = np.zeros(m+1)        # Diagonal elements of Lanczos matrix
    beta = np.zeros(m)           # Sub- and super-diagonal elements of Lanczos matrix
    v = np.zeros((m+1,len(vin)), dtype=complex)     # Rows of v contain the vectors that span the Krylov subspace.
    normin = np.linalg.norm(vin)
    v[0,:] = vin / normin
    error = -1.0
    order = 0
    for k in range(0,m+1):
        alpha[k] = np.vdot(v[k,:], H@v[k,:]).real

        #==== Recurrence ====#
        if k <= m-1:
            if k >= 1:
                rk = H@v[k,:] - alpha[k]*v[k,:] - beta[k-1]*v[k-1,:]
            elif k == 0:
                rk = H@v[k,:] - alpha[k]*v[k,:]
            beta[k] = np.linalg.norm(rk)
            v[k+1,:] = rk / beta[k]

        #==== Diagonalize the (tridiagonal) Lanczos matrix ====#
        egval, egvec = scipy.linalg.eigh_tridiagonal(alpha[:k+1], beta[:k])
        cf = egvec @ (np.exp(-1j*dt*egval) * egvec[0,:])     # len(cf) = k+1
        #^^ cf contains the coefficients of the linear combination that gives the vector
        # after stepping forward.

        #==== Error estimate ====#
        if k >= 1:
            error = np.linalg.norm(cf - cf_prev)
            if error < tol:
                order = k
                break

        cf_prev = np.hstack((np.ravel(cf), 0.0))

        
    vout = normin * v[:order+1,:].T @ cf
    return vout, error, order
#=============================================================


#=============================================================
def calc_td_error(H, v_prev, v_curr, v_next, dt):
    Hv = H @ v_curr
    verr = Hv - 1j*(v_next-v_prev)/(2*dt)
    rel_err = np.linalg.norm(verr) / np.linalg.norm(Hv)
    return rel_err
#=============================================================


#=============================================================
def evolve(mol, cf_in, cf_mo, cf_b, T, V, D, laser:field_cos2, dt, tfinal, tinit=0.0):

    print('here1', cf_in.shape, cf_mo.shape, flush=True)
    nao, nmo = cf_mo.shape
    #OLD pw_k = tpw.assemble_ks(kxvec, kyvec, kzvec)
    #OLD 
    #OLD Sx = tpw.ovlp_tpw_1d(kxvec, xlim[0], xlim[1], w)
    #OLD Sy = tpw.ovlp_tpw_1d(kyvec, ylim[0], ylim[1], w)
    #OLD Sz = tpw.ovlp_tpw_1d(kzvec, zlim[0], zlim[1], w)
    #OLD 
    #OLD Sx_ = np.sum(Sx, axis=0)
    #OLD Sy_ = np.sum(Sy, axis=0)
    #OLD Sz_ = np.sum(Sz, axis=0)
    #OLD print('here2', flush=True)
    #OLD 
    #OLD #------------------------------------------------------------------------
    #OLD def _get_transformed_kin():
    #OLD     #==== Calculates <AO|T|AO> and <AO|T|tPW> ====#
    #OLD     Tmol_ao = - np.array( [mol.intor('int1e_ipipovlp', comp=9).reshape(3, 3, nao, nao)[i,i,:,:]
    #OLD                         for i in range(3)] ) / 2
    #OLD     Tcross_ao = tpw.get_kin_cross_cart(mol, pw_k, xlim, ylim, zlim, w)
    #OLD 
    #OLD     #==== Transforms to <MO|T|MO> and <MO|T|tPW> ====#
    #OLD     Tmol = np.zeros((3,nmo,nmo))
    #OLD     Tcross = np.zeros((3,nmo,Tcross_ao.shape[2]), dtype=complex)
    #OLD     for i in range(3):
    #OLD         Tmol[i,:,:] = cf_mo.T @ Tmol_ao[i,:,:] @ cf_mo
    #OLD         Tcross[i,:,:] = cf_mo.T @ Tcross_ao[i,:,:]
    #OLD 
    #OLD     #==== Calculates <tPW_i|T_i|tPW_i> for i=x,y,z ====#
    #OLD     Tx_tpw = tpw.kin_tpw_1d(kxvec, w, Sreg=Sx)
    #OLD     Ty_tpw = tpw.kin_tpw_1d(kyvec, w, Sreg=Sy)
    #OLD     Tz_tpw = tpw.kin_tpw_1d(kzvec, w, Sreg=Sz)
    #OLD     Ttpw = ((Tx_tpw, Sy_, Sz_),
    #OLD             (Sx_, Ty_tpw, Sz_),
    #OLD             (Sx_, Sy_, Tz_tpw))
    #OLD 
    #OLD     #==== Calculates final T in cf_b rep. ====#
    #OLD     T = np.zeros((cf_b.shape[1],cf_b.shape[1]), dtype=complex)
    #OLD     for i in range(3):
    #OLD         T += tpw.transform_block(cf_b, Tmol[i], Tcross[i], Ttpw[i])
    #OLD 
    #OLD     return T
    #OLD #------------------------------------------------------------------------
    #OLD 
    #OLD #------------------------------------------------------------------------
    #OLD def _get_transformed_vnuc():
    #OLD     #==== Calculates <AO|V|AO> and <AO|V|tPW> ====#
    #OLD     Vmol = mol.intor('int1e_nuc_sph')
    #OLD     Vcross = tpw.get_vnuc_cross(mol, pw_k, xlim, ylim, zlim, w)
    #OLD 
    #OLD     #==== Transforms to <MO|V|MO> and <MO|V|tPW> ====# 
    #OLD     Vmol = cf_mo.T @ Vmol @ cf_mo
    #OLD     Vcross = cf_mo.T @ Vcross
    #OLD 
    #OLD     #==== Calculates <tPW|V|tPW> ====#
    #OLD     nks = (len(kxvec), len(kyvec), len(kzvec))
    #OLD     Volume = (xlim[1]-xlim[0]+2*w) * (ylim[1]-ylim[0]+2*w) * (zlim[1]-zlim[0]+2*w)
    #OLD     qint = (kxvec[1]-kxvec[0],
    #OLD             kyvec[1]-kyvec[0],
    #OLD             kzvec[1]-kzvec[0])
    #OLD     nM = (2*nks[0], 2*nks[1], 2*nks[2])
    #OLD     Zn = mol.atom_charge(0)
    #OLD     ctr = mol.atom_coord(0)
    #OLD     Vcirc = pwcb.calc_vnuc_circulant_ts(Zn, ctr, nks, qint, nM, w, xlim, ylim, zlim, nfactor=Volume, 
    #OLD                                         nu0=nu0, rtol=rtol, atol=atol, rtol0=rtol0, atol0=atol0)
    #OLD     #Vcirc = np.zeros(nM)
    #OLD     
    #OLD     return tpw.transform_block_toeplitz(cf_b, Vmol, Vcross, Vcirc, nks)
    #OLD #------------------------------------------------------------------------
    #OLD 
    #OLD #------------------------------------------------------------------------
    #OLD def _get_transformed_dip():
    #OLD     #==== Calculates <AO|D|AO> and <AO|D|tPW> ====#
    #OLD     Dmol_ao = mol.intor('int1e_r_sph', comp=3)
    #OLD     Dcross_ao = tpw.get_dip_cross(mol, pw_k, xlim, ylim, zlim, w)
    #OLD 
    #OLD     #==== Transforms to <MO|D|MO> and <MO|D|tPW> ====#
    #OLD     Dmol = np.zeros((3,nmo,nmo))
    #OLD     Dcross = np.zeros((3,nmo,Dcross_ao.shape[2]), dtype=complex)
    #OLD     for i in range(3):
    #OLD         Dmol[i,:,:] = cf_mo.T @ Dmol_ao[i,:,:] @ cf_mo
    #OLD         Dcross[i,:,:] = cf_mo.T @ Dcross_ao[i,:,:]
    #OLD 
    #OLD     #==== Calculates <tPW_i|D_i|tPW_i> for i=x,y,z ====#
    #OLD     Dx_tpw = tpw.dip_tpw_1d(kxvec, xlim[0], xlim[1], w, Sreg=Sx)
    #OLD     Dy_tpw = tpw.dip_tpw_1d(kyvec, ylim[0], ylim[1], w, Sreg=Sy)
    #OLD     Dz_tpw = tpw.dip_tpw_1d(kzvec, zlim[0], zlim[1], w, Sreg=Sz)
    #OLD     Dtpw = ((Dx_tpw, Sy_, Sz_),
    #OLD             (Sx_, Dy_tpw, Sz_),
    #OLD             (Sx_, Sy_, Dz_tpw))
    #OLD 
    #OLD     #==== Calculates final D in cf_b rep. ====#
    #OLD     D = np.zeros((3,cf_b.shape[1],cf_b.shape[1]), dtype=complex)
    #OLD     for i in range(3):
    #OLD         D[i,:,:] = tpw.transform_block(cf_b, Dmol[i], Dcross[i], Dtpw[i])
    #OLD         
    #OLD     return D
    #OLD #------------------------------------------------------------------------
    #OLD 
    #OLD 
    #OLD time0 = time.time()
    #OLD T = _get_transformed_kin()
    #OLD print('Computation of T takes %.3f s' % (time.time() - time0), flush=True)
    #OLD 
    #OLD time0 = time.time()
    #OLD V = _get_transformed_vnuc()
    #OLD print('Computation of V takes %.3f s' % (time.time() - time0), flush=True)
    #OLD 
    #OLD time0 = time.time()
    #OLD D = _get_transformed_dip()
    #OLD print('Computation of D takes %.3f s' % (time.time() - time0), flush=True)
    #OLD 
    H0 = T + V
    print('h0 = ', H0.shape)
        
    #print('H0 MO = ', H0[:nmo, :nmo])
    #print('T MO = ', T[:nmo, :nmo])
    #print('V MO = ', V[:nmo, :nmo])
    #
    #print('diag H0 ePW = ', np.diag(H0)[nmo:])
    #print('diag T ePW = ', np.diag(T)[nmo:])
    #print('diag V ePW = ', np.diag(V)[nmo:])

    #egval, egvec = scipy.linalg.eigh(H0[:nmo,:nmo])
    #print("n egvec MO = ", len(egval))
    #print("egval MO = ", egval)

    
    egval, egvec = scipy.linalg.eigh(H0)
    print("n egvec = ", len(egval))
    print("first 300 egvals = ", egval[:300])

    dtf = dt * 1e-3
    dtau = dtf * FS2AU
    nsteps = round((tfinal-tinit) / dtf)
    t = tinit * FS2AU
    wfn_curr = cf_in.copy()
    for i in range(nsteps):
        efield = laser.get_efield(t)
        H = H0 + efield*D[2]  #np.tensordot(efield, D, axes=(0,0))
        wfn_next, lz_err, lz_order = step_lanczos(H, wfn_curr, dtau)
        
        if i >= 1:
            energy = np.vdot(wfn_curr, H@wfn_curr).real
            dipole = np.array([np.vdot(wfn_curr, D_@wfn_curr).real for D_ in D])
            prob_mo = np.linalg.norm(wfn_curr[:nmo])**2
            prob_epw = np.linalg.norm(wfn_curr[nmo:])**2
            error = calc_td_error(H, wfn_prev, wfn_curr, wfn_next, dtau)
            print('\n' +
                  f'{i}  t = {t/FS2AU:.5f} fs  |  Prop. error = {error:.8e}', flush=True)
            print(f'   Lanczos order = {lz_order}  |  Lanczos error = {lz_err:.8e}')
            print(f'   energy = {energy:.6f}  |  dipole = {dipole[0]:.6f} {dipole[1]:.6f} {dipole[2]:.6f}')
            print(f'   MO probability = {prob_mo:.8e}  |  ePW probability = {prob_epw:.8e}')
            
        wfn_prev = wfn_curr.copy()
        wfn_curr = wfn_next.copy()
        t += dtau

    return
#=============================================================
