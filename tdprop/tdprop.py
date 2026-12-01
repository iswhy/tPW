import numpy as np
import scipy



#=============================================================
def step_lanczos(H, vin, dt, tol=1E-6, m=10):

    '''
    tol:
      Error tolerance to terminate Lanczos iteration.
    m:
      Max order, the actual order can be less or equal to m.
    '''
    
    vin = np.unravel(vin)
    
    alpha = np.zeros(m+1)        # Diagonal elements of Lanczos matrix
    beta = np.zeros(m)           # Sub- and super-diagonal elements of Lanczos matrix
    v = np.zeros((m+1,len(vin)), dtype=complex)     # Rows of v contain the vectors that span the Krylov subspace.
    normin = np.linalg.norm(vin)
    v[0,:] = vin / normin
    error = -1.0
    order = 0
    for k in range(0,m+1):
        alpha[k] = np.vdot(vk, H@vk).real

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


def evolve():

    Sx = ovlp_tpw_1d(kxvec, xlim[0], xlim[1], w)
    Sy = ovlp_tpw_1d(kyvec, ylim[0], ylim[1], w)
    Sz = ovlp_tpw_1d(kzvec, zlim[0], zlim[1], w)

    Sx_ = np.sum(Sx, axis=0)
    Sy_ = np.sum(Sy, axis=0)
    Sz_ = np.sum(Sz, axis=0)
    
    #------------------------------------------------------------------------
    def _get_transformed_kin():
        Tmol = - np.array( [mol.intor('int1e_ipipovlp', comp=9).reshape(3, 3, nao, nao)[i,i,:,:]
                            for i in range(3)] ) / 2
        Tcross = tpw.get_kin_cross_cart(mol, pw_k, xlim, ylim, zlim, w)
        
        Tx_tpw = kin_tpw_1d(kxvec, w, Sreg=Sx)
        Ty_tpw = kin_tpw_1d(kyvec, w, Sreg=Sy)
        Tz_tpw = kin_tpw_1d(kzvec, w, Sreg=Sz)
        
        Ttpw = ((Tx_tpw, Sy_, Sz_),
                (Sx_, Ty_tpw, Sz_),
                (Sx_, Sy_, Tz_tpw))
        T = np.zeros((cf_b.shape[1],cf_b.shape[1]), dtype=complex)
        for i in range(3):
            T += tpw.transform_block(cf_b, Tmol[i], Tcross[i], Ttpw[i])

        return T
    #------------------------------------------------------------------------

    #------------------------------------------------------------------------
    def _get_transformed_vnuc():
        Vmol = mol.intor('int1e_nuc_sph')
        Vcross = tpw.get_vnuc_cross(mol, pw_k, xlim, ylim, zlim, w)
        nks = (len(kxvec), len(kyvec), len(kzvec))
        Volume = (xlim[1]-xlim[0]+2*w) * (ylim[1]-ylim[0]+2*w) * (zlim[1]-zlim[0]+2*w)
        qint = (kxvec[1]-kxvec[0],
                kyvec[1]-kyvec[0],
                kzvec[1]-kzvec[0])
        nM = (2*nks[0], 2*nks[1], 2*nks[2])
        Zn = mol.atom_charge(0)
        ctr = mol.atom_coord(0)
        Vcirc = pwcb.calc_vnuc_circulant_ts(Zn, ctr, nks, qint, nM, w, xlim, ylim, zlim, nfactor=Volume, 
                                            nu0=nu0, rtol=rtol, atol=atol, rtol0=rtol0, atol0=atol0)
        return tpw.transform_block_toeplitz(cf_b, Vmol, Vcross, Vcirc, nks)
    #------------------------------------------------------------------------

    #------------------------------------------------------------------------
    def _get_transformed_dip():
        #Dmol =
        Dcross = tpw.get_dipole_cross(mol, pw_k, xlim, ylim, zlim, w):
        D = transform_block(cf_b, Dmol, Dcross, Dtpw)
        return D
    #------------------------------------------------------------------------


    T = _get_transformed_kin()
    V = _get_transformed_vnuc()
    D = _get_transformed_dip()

    for i in range():
        H = T + V + 
    
    

        cccc = step_lanczos()
