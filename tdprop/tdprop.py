import numpy as np
import scipy
import tPW.tpw as tpw
import tPW.pwcb.pwcb as pwcb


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


#=============================================================
def evolve(mol, cf_mo, cf_b, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, nu0=6, rtol=1e-13, atol=1e-13, 
           rtol0=1e-10, atol0=1e-10):

    nao, nmo = cf_mo.shape
    pw_k = tpw.assemble_ks(kxvec, kyvec, kzvec)
    
    Sx = tpw.ovlp_tpw_1d(kxvec, xlim[0], xlim[1], w)
    Sy = tpw.ovlp_tpw_1d(kyvec, ylim[0], ylim[1], w)
    Sz = tpw.ovlp_tpw_1d(kzvec, zlim[0], zlim[1], w)

    Sx_ = np.sum(Sx, axis=0)
    Sy_ = np.sum(Sy, axis=0)
    Sz_ = np.sum(Sz, axis=0)
    
    #------------------------------------------------------------------------
    def _get_transformed_kin():
        #==== Calculates <AO|T|AO> and <AO|T|tPW> ====#
        Tmol_ao = - np.array( [mol.intor('int1e_ipipovlp', comp=9).reshape(3, 3, nao, nao)[i,i,:,:]
                            for i in range(3)] ) / 2
        Tcross_ao = tpw.get_kin_cross_cart(mol, pw_k, xlim, ylim, zlim, w)

        #==== Transforms to <MO|T|MO> and <MO|T|tPW> ====#
        Tmol = np.zeros((3,nmo,nmo))
        Tcross = np.zeros((3,nmo,Tcross_ao.shape[2]), dtype=complex)
        for i in range(3):
            Tmol[i,:,:] = cf_mo.T @ Tmol_ao[i,:,:] @ cf_mo
            Tcross[i,:,:] = cf_mo.T @ Tcross_ao[i,:,:]

        #==== Calculates <tPW_i|T_i|tPW_i> for i=x,y,z ====#
        Tx_tpw = tpw.kin_tpw_1d(kxvec, w, Sreg=Sx)
        Ty_tpw = tpw.kin_tpw_1d(kyvec, w, Sreg=Sy)
        Tz_tpw = tpw.kin_tpw_1d(kzvec, w, Sreg=Sz)
        Ttpw = ((Tx_tpw, Sy_, Sz_),
                (Sx_, Ty_tpw, Sz_),
                (Sx_, Sy_, Tz_tpw))

        #==== Calculates final T in cf_b rep. ====#
        T = np.zeros((cf_b.shape[1],cf_b.shape[1]), dtype=complex)
        for i in range(3):
            T += tpw.transform_block(cf_b, Tmol[i], Tcross[i], Ttpw[i])

        return T
    #------------------------------------------------------------------------

    #------------------------------------------------------------------------
    def _get_transformed_vnuc():
        #==== Calculates <AO|V|AO> and <AO|V|tPW> ====#
        Vmol = mol.intor('int1e_nuc_sph')
        Vcross = tpw.get_vnuc_cross(mol, pw_k, xlim, ylim, zlim, w)

        #==== Transforms to <MO|V|MO> and <MO|V|tPW> ====# 
        Vmol = cf_mo.T @ Vmol @ cf_mo
        Vcross = cf_mo.T @ Vcross

        #==== Calculates <tPW|V|tPW> ====#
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
        Vcirc = np.zeros(nM)
        
        return tpw.transform_block_toeplitz(cf_b, Vmol, Vcross, Vcirc, nks)
    #------------------------------------------------------------------------

    #------------------------------------------------------------------------
    def _get_transformed_dip():
        #==== Calculates <AO|D|AO> and <AO|D|tPW> ====#
        Dmol = mol.intor('int1e_r_sph', comp=3)
        Dcross = tpw.get_dip_cross(mol, pw_k, xlim, ylim, zlim, w)

        #==== Transforms to <MO|D|MO> and <MO|D|tPW> ====# 
        for i in range(3):
            Dmol[i,:,:] = cf_mo.T @ Dmol[i,:,:] @ cf_mo
            Dcross[i,:,:] = cf_mo.T @ Dcross[i,:,:]

        #==== Calculates <tPW_i|D_i|tPW_i> for i=x,y,z ====#
        Dx_tpw = tpw.dip_tpw_1d(kxvec, xlim[0], xlim[1], w, Sreg=Sx)
        Dy_tpw = tpw.dip_tpw_1d(kyvec, ylim[0], ylim[1], w, Sreg=Sy)
        Dz_tpw = tpw.dip_tpw_1d(kzvec, zlim[0], zlim[1], w, Sreg=Sz)
        Dtpw = ((Dx_tpw, Sy_, Sz_),
                (Sx_, Dy_tpw, Sz_),
                (Sx_, Sy_, Dz_tpw))

        #==== Calculates final D in cf_b rep. ====#
        D = np.zeros((3,cf_b.shape[1],cf_b.shape[1]), dtype=complex)
        for i in range(3):
            D[i,:,:] = tpw.transform_block(cf_b, Dmol[i], Dcross[i], Dtpw[i])
            
        return D
    #------------------------------------------------------------------------


    T = _get_transformed_kin()
    V = _get_transformed_vnuc()
    D = _get_transformed_dip()
    H = T + V
    print('H=', H[:nmo, :nmo])
    print('T=', T[:nmo, :nmo])
    print('V=', V[:nmo, :nmo])

    egval, egvec = scipy.linalg.eigh(H)
    print("n egvec = ", len(egval))
    print("egval = ", egval)
    #for i in range():
    #    H = T + V + 
    #    cccc = step_lanczos()

    return
#=============================================================
