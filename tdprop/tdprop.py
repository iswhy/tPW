import time
import numpy as np
import scipy
from scipy.linalg import cho_factor, cho_solve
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
        #vv consider storing H@v[k,:] since it's needed in multiple places.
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
        cf = egvec @ (np.exp(-1j*dt*egval) * egvec[0,:].conj())     # len(cf) = k+1
        #^^ cf contains the coefficients of the linear combination that gives the vector
        # after stepping forward.

        #==== Error estimate ====#
        if k >= 1:
            error = np.linalg.norm(cf - cf_prev)
            order = k
            if error < tol:
                break

        cf_prev = np.hstack((np.ravel(cf), 0.0))

        
    vout = normin * v[:order+1,:].T @ cf
    return vout, error, order
#=============================================================


#=============================================================
def step_lanczos_S(Smol, Scross, Stpw, Tmol, Tcross, Ttpw:tuple, Vmol, Vcross, Vcirc, Imol, Icross, Itpw, 
                   field_factor, vin, dt, W=None, Sa=None, ipol=None, tol=1E-6, m=10):

    '''
    tol:
      Error tolerance to terminate Lanczos iteration.
    m:
      Max order, the actual order can be less or equal to m.

    Ttpw:
      Tuple of three elements. Each element is itself a tuple of three matrices. Th 1st level elements
      correspond to the kinetic energy operators in the three Cartesian directions. The 2nd level
      elements correspond to the three 1D Cartesian factors whose tensor product yields the
      corresponding 1st-level kinetic energy operators.
         Ttpw = ((Tx_1d, Sy_1d, Sz_1d),
                 (Sx_1d, Ty_1d, Sz_1d),
                 (Sx_1d, Sy_1d, Tz_1d))
    Stpw:
      Tuple of three elements, which are either an np.ndarray or a tuple. In the first case, the 
      elements are the three Cartesian factors of tPW overlaps. In the second case, the elements
      are the output of cho_factor (which is itself a tuple) on the three Cartesian factors of tPW 
      overlaps. Use the second case to bypass repeated computations of Cholesky factorization, which 
      will speed up the computation.
    field_factor:
      efield or vecpot/LSPEED.
    I:
      Interaction operators.
    W:
      W = R @ Scross.conj().T, where R is the inverse of the overlap matrix of the 3D tPWs.
    Sa:
      Sa = Smol - Scross @ W. Other than this array, the output of cho_factor on it is also accepted,
      using which a speed-up can be observed.
    '''

    nks = (Ttpw[0][0].shape[0], Ttpw[0][1].shape[0], Ttpw[0][2].shape[0])
    #^^ Refer to the description of Ttpw above.
    vin = np.ravel(vin)
    nmo = Smol.shape[0]
    
    #-------------------------------------------------------
    def _apply_H(vi):
        vo = np.zeros_like(vi)
        for i in range(3):
            vo += tpw.mvmul_block(vi, Tmol[i], Tcross[i], Ttpw[i])
        vo += tpw.mvmul_block_toeplitz(vi, Vmol, Vcross, Vcirc, nks)
        if ipol is not None:
            vo += tpw.mvmul_block(vi, Imol[ipol], Icross[ipol], Itpw[ipol]) * field_factor[ipol]
        else:
            for i in range(3):
                vo += tpw.mvmul_block(vi, Imol[i], Icross[i], Itpw[i]) * field_factor[i]
        return vo
    #-------------------------------------------------------


    if all( [isinstance(elem, np.ndarray) for elem in Stpw] ):
        #vv cho_factor returns a tuple.
        cho_Stpw = tuple( [cho_factor(mat, lower=True) for mat in Stpw] )
    elif all( [isinstance(elem, tuple) for elem in Stpw] ):
        cho_Stpw = Stpw
        Stpw = list(Stpw)
        Stpw = tuple( [tup[0]@tup[0].conj().T for tup in Stpw] )   # Update Stpw so now it contains the matrices.
    #^^ cho_Stpw is a tuple of three elements, each of which is a tuple containing the Cholesky factor
    # of Stpw[i] and its lower status.

    if W is None:
        #vv tpw.apply_3kroni_mat accepts np.adarray or tuple for its first three parameters.
        # Passing the Cholesky factors of Stpw[:3] to step_lanczos_S will given you speed-up gain.
        W = tpw.apply_3kroni_mat(cho_Stpw[0], cho_Stpw[1], cho_Stpw[2], Scross.conj().T)

    if Sa is None:
        Sa = Smol - Scross @ W
    if isinstance(Sa, np.ndarray):
        La, lowa = cho_factor(Sa, lower=True)
    elif isinstance(Sa, tuple):
        La, lowa = Sa



    
    #-------------------------------------------------------
    def _solve_z(h):
        z = np.zeros(len(vin), dtype=complex)
        wc = tpw.apply_3kroni_mat(cho_Stpw[0], cho_Stpw[1], cho_Stpw[2], h[nmo:])
        z[:nmo] = cho_solve((La, lowa), h[:nmo] - Scross @ wc)
        z[nmo:] = wc - W @ z[:nmo]
        return z
    #-------------------------------------------------------
        
        
    
    alpha = np.zeros(m+1)        # Diagonal elements of Lanczos matrix
    beta = np.zeros(m)           # Sub- and super-diagonal elements of Lanczos matrix
    v = np.zeros((m+1,len(vin)), dtype=complex)     # Rows of v contain the vectors that span the Krylov subspace.
    normin = np.sqrt( np.vdot(vin, tpw.mvmul_block(vin, Smol, Scross, Stpw)) )
    v[0,:] = vin / normin
    
    error = -1.0
    order = 0
    for k in range(0,m+1):
        hk = _apply_H(v[k,:])
        alpha[k] = np.vdot(v[k,:], hk).real
    
        #==== Recurrence ====#
        if k <= m-1:
            zk = _solve_z(hk)
            if k >= 1:
                rk = zk - alpha[k]*v[k,:] - beta[k-1]*v[k-1,:]
            elif k == 0:
                rk = zk - alpha[k]*v[k,:]
            beta[k] = np.sqrt( np.vdot(rk, tpw.mvmul_block(rk, Smol, Scross, Stpw)).real )
            v[k+1,:] = rk / beta[k]
    
        #==== Diagonalize the (tridiagonal) Lanczos matrix ====#
        egval, egvec = scipy.linalg.eigh_tridiagonal(alpha[:k+1], beta[:k])
        cf = egvec @ (np.exp(-1j*dt*egval) * egvec[0,:].conj())     # len(cf) = k+1
        #^^ cf contains the coefficients of the linear combination that gives the vector
        # after stepping forward.
    
        #==== Error estimate ====#
        if k >= 1:
            error = np.linalg.norm(cf - cf_prev)
            #print(f'   Krylov : {k}  {error:.6e}')
            order = k
            if error < tol:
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
def calc_td_error_northo(Hv, Smol, Scross, Stpw, v_prev, v_next, dt):
    verr = Hv - 1j*tpw.mvmul_block(v_next-v_prev, Smol, Scross, Stpw)/(2*dt)
    rel_err = np.linalg.norm(verr) / np.linalg.norm(Hv)
    #^^ Note that the norms above do not use the S-norm formula, need to think about it.
    return rel_err
#=============================================================


#=============================================================
def evolve(mol, cf_in, cf_mo, cf_b, T, V, D, P, laser:field_sin2, dt, tfinal, tinit=0.0, gg='l'):

    nao, nmo = cf_mo.shape        # nao and cf_mo are not needed, only nmo is needed. Get it from somewhere else.
    H0 = T + V
    print('H0 shape = ', H0.shape)
    print('max Pz = ', np.max(np.abs(P[2])))
    print('min Pz = ', np.min(np.abs(P[2])))
        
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

    assert gg == 'l' or gg == 'v'
    
    egval, egvec = scipy.linalg.eigh(H0)
    print("n egvec = ", len(egval))
    print("first 300 egvals = ", egval[:300])

    dtf = dt * 1e-3
    dtau = dtf * FS2AU
    nsteps = round((tfinal-tinit) / dtf)
    t = tinit * FS2AU
    wfn_curr = cf_in.copy()
    for i in range(nsteps):
        efield = laser.get_efield_sin2(t)
        vecpot = laser.get_vecp_sin2(t)

        efield2 = laser.get_efield_sin2(t+dtau/2)
        vecpot2 = laser.get_vecp_sin2(t+dtau/2)
        if gg == 'l':
            H = H0 + efield*D[2]  #np.tensordot(efield, D, axes=(0,0))
            H2 = H0 + efield2*D[2]  #np.tensordot(efield, D, axes=(0,0))
        elif gg == 'v':
            H = H0 + vecpot*P[2]/LSPEED  #np.tensordot(efield, D, axes=(0,0))
            H2 = H0 + vecpot2*P[2]/LSPEED  #np.tensordot(efield, D, axes=(0,0))
        #print('WARNING: the field has been set to zero.')
        wfn_next, lz_err, lz_order = step_lanczos(H2, wfn_curr, dtau)
        
        if i >= 1:
            energy = np.vdot(wfn_curr, H@wfn_curr).real
            dipole = np.array([np.vdot(wfn_curr, D_@wfn_curr).real for D_ in D])
            #velocity = np.array([0, 0, vecpot/LSPEED]) - np.array([np.vdot(wfn_curr, P_@wfn_curr).real for P_ in P])
            velocity = np.array([np.vdot(wfn_curr, P_@wfn_curr).real for P_ in P])
            prob_mo = np.linalg.norm(wfn_curr[:nmo])**2
            prob_epw = np.linalg.norm(wfn_curr[nmo:])**2
            error = calc_td_error(H, wfn_prev, wfn_curr, wfn_next, dtau)
            print('\n' +
                  f'{i}  t = {t/FS2AU:.5f} fs  |  Prop. error = {error:.8e}', flush=True)
            print(f'   Lanczos order = {lz_order}  |  Lanczos error = {lz_err:.8e}')
            print(f'   energy = {energy:.6f}  |  dipole = {dipole[0]:.6f} {dipole[1]:.6f} {dipole[2]:.6f}', end='')
            print(f'  |  velocity = {velocity[0]:.6f} {velocity[1]:.6f} {velocity[2]:.6f}')
            print(f'   MO probability = {prob_mo:.8e}  |  ePW probability = {prob_epw:.8e}')
            
        wfn_prev = wfn_curr.copy()
        wfn_curr = wfn_next.copy()
        t += dtau

    return
#=============================================================


#=============================================================
def evolve_northo(mol, cf_in, cf_mo, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, laser:field_sin2, dt, tfinal,
                  tinit=0.0, gg='l', ipol=2, obs_freq=10, tolkv=1E-6, mkv=10):

    nao, nmo = cf_mo.shape        # nao and cf_mo are not needed, only nmo is needed. Get it from somewhere else.
    nks = (len(kxvec), len(kyvec), len(kzvec))

    assert ipol == 2, 'At the moment, ipol can only be equal to 2.'

    operators = tpw.get_op_blocks('stvdp', mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, cf_mo=cf_mo)
    Smol, Scross, Stpw = operators['s']
    Tmol, Tcross, Ttpw = operators['t']
    Vmol, Vcross, Vcirc = operators['v']
    Dmol, Dcross, Dtpw = operators['d']
    Pmol, Pcross, Ptpw = operators['p'] 
    if gg == 'l':
        Imol, Icross, Itpw = operators['d']
    elif gg == 'v':
        Imol, Icross, Itpw = operators['p'] 


        
    P_MO = np.array([ np.diag(Pmol[i]).real for i in range(3) ])
    P_tPW = np.array([ np.kron(np.kron(np.diag(Ptup[0]), np.diag(Ptup[1])), np.diag(Ptup[2])).real
                       for Ptup in Ptpw ])
    if np.prod(nks) <= 3000:
        Pfull = np.zeros((nmo+np.prod(nks),nmo+np.prod(nks)), dtype=complex)
        p_egval = np.zeros((3,nmo+np.prod(nks)))
        for i in range(3):
            Ptpw_full = np.kron(np.kron(Ptpw[i][0], Ptpw[i][1]), Ptpw[i][2])
            Pfull[:nmo,:] = np.hstack((Pmol[i], Pcross[i]))
            Pfull[nmo:,:] = np.hstack((Pcross[i].conj().T, Ptpw_full))
            p_egval[i] = np.linalg.eigvals(Pfull).real

            
    for i in range(3):
        print(f'  {i+1}  Max min <P> mol = {np.max(P_MO[i]):.6e}  {np.min(P_MO[i]):.6e}')
        print(f'    Max min <P> tpw = {np.max(P_tPW[i]):.6e}  {np.min(P_tPW[i]):.6e}')
        if np.prod(nks) <= 3000:
            print(f'    Max min P_full eigval = {np.max(p_egval[i]):.6e}  {np.min(p_egval[i]):.6e}')

        
    cho_Stpw = tuple( [cho_factor(mat, lower=True) for mat in Stpw] )
    W = tpw.apply_3kroni_mat(cho_Stpw[0], cho_Stpw[1], cho_Stpw[2], Scross.conj().T)
    Sa = Smol - Scross @ W
    cho_Sa = cho_factor(Sa, lower=True)
        
    #-------------------------------------------------------
    def _apply_H(vi, ff):
        vo = np.zeros_like(vi)
        for i in range(3):
            vo += tpw.mvmul_block(vi, Tmol[i], Tcross[i], Ttpw[i])
        vo += tpw.mvmul_block_toeplitz(vi, Vmol, Vcross, Vcirc, nks)
        if ipol is not None:
            vo += tpw.mvmul_block(vi, Imol[ipol], Icross[ipol], Itpw[ipol]) * ff[ipol]
        else:
            for i in range(3):
                vo += tpw.mvmul_block(vi, Imol[i], Icross[i], Itpw[i]) * ff[i]
        return vo
    #-------------------------------------------------------

    
    dtf = dt * 1e-3
    dtau = dtf * FS2AU
    nsteps = round((tfinal-tinit) / dtf)
    t = tinit * FS2AU
    wfn_curr = cf_in.copy()
    for i in range(nsteps):
        
        if gg == 'l':
            ff2 = (0.0, 0.0, laser.get_efield_sin2(t+dtau/2))
        elif gg == 'v':
            ff2 = (0.0, 0.0, laser.get_vecp_sin2(t+dtau/2) / LSPEED)
        #print('WARNING: the field has been set to zero.')
        
        wfn_next, lz_err, lz_order = \
            step_lanczos_S(Smol, Scross, cho_Stpw, Tmol, Tcross, Ttpw, Vmol, Vcross, Vcirc, 
                           Imol, Icross, Itpw, ff2, wfn_curr, dtau, W=W, Sa=cho_Sa, ipol=ipol,
                           tol=tolkv, m=mkv)

        print('\n' +
              f'{i}  t = {t/FS2AU:.5f} fs', flush=True)
        print(f'   Lanczos order = {lz_order}  |  Lanczos error = {lz_err:.8e}', flush=True)

        if i % obs_freq == 0:
            efield = np.array([0.0, 0.0, laser.get_efield_sin2(t)])
            vecpot = np.array([0.0, 0.0, laser.get_vecp_sin2(t)])
            if gg == 'l':
                ff = efield
            elif gg == 'v':
                ff = vecpot / LSPEED

            norm_t = np.sqrt( np.vdot(wfn_curr, tpw.mvmul_block(wfn_curr, Smol, Scross, Stpw)) )
            H_wfn = _apply_H(wfn_curr, ff)
            energy = np.vdot(wfn_curr, H_wfn).real
            print(f'   Norm = {norm_t:.10f}  |  Energy = {energy:.6f}', flush=True)
            
            dipole = np.array([np.vdot(wfn_curr,
                                       tpw.mvmul_block(wfn_curr, Dmol[i], Dcross[i], Dtpw[i])).real
                               for i in range(3)])
            #velocity = vecpot/LSPEED - np.array([np.vdot(wfn_curr,
            #                                             tpw.mvmul_block(wfn_curr, Pmol[i], Pcross[i], Ptpw[i])).real
            #                                     for i in range(3)])
            print(f'   Dipole = {dipole[0]:.6f} {dipole[1]:.6f} {dipole[2]:.6f}', end='', flush=True)
            velocity = np.array([np.vdot(wfn_curr,
                                         tpw.mvmul_block(wfn_curr, Pmol[i], Pcross[i], Ptpw[i])).real
                                 for i in range(3)])
            print(f'  |  velocity = {velocity[0]:.6f} {velocity[1]:.6f} {velocity[2]:.6f}', flush=True)

            prob_mo = np.vdot(wfn_curr[:nmo], Smol@wfn_curr[:nmo])
            prob_epw = np.vdot(wfn_curr[nmo:], tpw.apply_3kron(Stpw[0], Stpw[1], Stpw[2], wfn_curr[nmo:]))
            print(f'   MO probability = {prob_mo:.8e}  |  ePW probability = {prob_epw:.8e}', flush=True)

            if i >= 1:
                error = calc_td_error_northo(H_wfn, Smol, Scross, Stpw, wfn_prev, wfn_next, dtau)
                print(f'   Prop. error = {error:.8e}', flush=True)
            
        wfn_prev = wfn_curr.copy()
        wfn_curr = wfn_next.copy()
        t += dtau

    return
#=============================================================
