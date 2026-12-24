from dataclasses import dataclass
import math, scipy, time
import numpy as np
from functools import partial
from scipy.sparse.linalg import LinearOperator, svds
from scipy.linalg import cho_factor, cho_solve
from aopwints_xa import integral_mix_edit as aopw_xa
import cint_gpw as aopw_xn
from pyscf import scf, gto, ao2mo
from pyscf.tools import fcidump
from tPW.ftn.f_tpw import FTPW_orthogonalize
import tPW.pwcb.pwcb as pwcb




#=============================================================
INTS_ALGO = 'xa'
#=============================================================


#=============================================================
@dataclass
class INT2e:
    index: tuple[int, int, int, int]
    value: complex
#============================================================


#============================================================
def set_algo(a):
    '''
    Sets the algorithm type to calculate the cross integrals between the AOs and
    PWs. Without setting the algorithm type, the default is "xa".

    a:
      A string specifying the algorithm type. It accepts "xa" or "xn".
    '''
    
    assert a.lower() == 'xa' or a.lower() == 'xn', \
        f'set_algo only accepts "xa" or "xn", but "{a}" is given.'
    global INTS_ALGO
    INTS_ALGO = a
    return
#============================================================


#============================================================
def space_resolution(klims:tuple):
    return 2 * np.pi / (klims[1]-klims[0])
#============================================================


#============================================================
def space_coverage(klims:tuple, Nk):
    dk = (klims[1] - klims[0]) / (Nk - 1)
    return np.pi / dk
#============================================================


#============================================================
def get_phase_ref(v, tol=1E-13):
    phase_factor = 1.0
    for j in range(len(v)):
        if np.abs(v[j]) >= tol:
            phase_factor = v[j] / np.abs(v[j])
            break

    return phase_factor
#============================================================


#============================================================
def mvmul_block(vin, amol, across, atpw:tuple):

    '''
    Performs matrix vector multiplication Av block-by-block in which the upper left block
    of A contains <MO|MO>, the upper right and lower left blocks contain <MO|tPW> and
    <tPW|MO>, respectively, and the bottom right block contains <tPW|tPW>. The <tPW|tPW>
    block is given by the tensor product of the three Cartesian factors associated with the
    corresponding Cartesian parts of the tPW. v can have multiple vectors stored in its
    columns.

    vin:
      Input vector(s).
    amol:
      The <MO|MO> (upper left) block.
    across:
      The <MO|tPW> (upper right) block.
    atpw:
      A tuple containing the three Cartesian factors making up the <tPW|tPW> (bottom right) block.
    '''

    nmo = amol.shape[1]

    vout1 = amol @ vin[:nmo]
    vout1 += across @ vin[nmo:]

    vout2 = across.conj().T @ vin[:nmo]
    if vin.ndim == 1:
        vout2 += apply_3kron(atpw[0], atpw[1], atpw[2], vin[nmo:])
    else:
        #OLDvin_ = vin[nmo:,:].T.copy()        # If vin is 2D, columns of vin[nmo:] are stored in rows of vin_.
        #OLDfor i in range(vin.shape[1]):
        #OLD    vout2[:,i] += apply_3kron(atpw[0], atpw[1], atpw[2], vin_[i,:])
        vout2 += apply_3kron_mat(atpw[0], atpw[1], atpw[2], vin[nmo:])

    if vin.ndim == 1:
        return np.hstack((vout1.ravel(), vout2.ravel()))
    else:
        return np.vstack((vout1, vout2))
#============================================================


#============================================================
def mvmul_block_toeplitz(vin, amol, across, acirc, ndims):

    '''
    Performs matrix vector multiplication Av block-by-block in which the upper left block
    of A contains <MO|MO>, the upper right and lower left blocks contain <MO|tPW> and
    <tPW|MO>, respectively, and the bottom right block contains <tPW|tPW>. The <tPW|tPW>
    block has a Toeplitz structure. v can have multiple vectors stored in its columns.

    vin:
      Input vector(s).
    amol:
      The <MO|MO> (upper left) block.
    across:
      The <MO|tPW> (upper right) block.
    acirc:
      The 3-level block circulant matrix of the <tPW|tPW> (bottom right) block.
    ndims:
      A tuple containing the sizes of the x, y, and z dimensions of the tPW. Their product
      gives the total number of tPWs.
    '''
    
    nmo = amol.shape[1]

    vout1 = amol @ vin[:nmo]
    vout1 += across @ vin[nmo:]

    vout2 = across.conj().T @ vin[:nmo]
    #print(acirc.shape, vin[nmo:].shape, ndims)
    vout2 += pwcb.matvec_3d_toeplitz(acirc, vin[nmo:], ndims)

    #fordebug time0 = time.time()
    #fordebug test1 = pwcb.matvec_3d_toeplitz(acirc, vin[nmo:], ndims)
    #fordebug print('Toeplitz time : %.3f s' % (time.time() - time0), flush=True)
    #fordebug 
    #fordebug time0 = time.time()
    #fordebug test2 = pwcb.matvec_3d_toeplitz_batch(acirc, vin[nmo:], ndims)
    #fordebug print('Toeplitz batched : %.3f s' % (time.time() - time0), flush=True)
    #fordebug 
    #fordebug print('Toeplitz norm1 = ', np.linalg.norm(test1), flush=True)
    #fordebug print('Toeplitz norm2 = ', np.linalg.norm(test2), flush=True)
    #fordebug print('Toeplitz error = ', np.max( np.abs(test1-test2) ), flush=True)
    #fordebug quit()
    
    if vin.ndim == 1:
        return np.hstack((vout1.ravel(), vout2.ravel()))
    else:
        return np.vstack((vout1, vout2))
#============================================================


#============================================================
def expec_block(cf, amol, across, atpw:tuple):
    expec = np.zeros(cf.shape[1], dtype=complex)
    Av = mvmul_block(cf, amol, across, atpw)
    for i in range(cf.shape[1]):
        expec[i] = np.vdot(cf[:,i], Av[:,i])

    return expec
#============================================================


#============================================================
def transform_block(cf, amol, across, atpw:tuple):

    return cf.conj().T @ mvmul_block(cf, amol, across, atpw)
#============================================================


#============================================================
def transform_block_toeplitz(cf, amol, across, acirc, ndims):

    return cf.conj().T @ mvmul_block_toeplitz(cf, amol, across, acirc, ndims)
#============================================================


#============================================================
def ovlp_tpw_1d(kvec, xl, xr, w):
    '''
    Calculates the overlap integral matrix among 1D tapered PWs.

    kvec:
      k points of each tPW.
    xl and xr:
      The positions of the left and right walls of the pure PW region.
    w:
      The 1/e width of the exponential tails of the tPWs.

    Returns:
      A 3D array Sreg, where Sreg[0], Sreg[1], and Sreg[2] contain overlap
      matrices in the left, center, and right regions, respectively. Sum these
      three matrices to get the total overlap matrix integrated over the entire
      axis.
    '''
    
    normsq = xr - xl + 2*w
    Sreg = np.zeros((3, len(kvec), len(kvec)), dtype=complex)
    for i, k1 in enumerate(kvec):
        for j, k2 in enumerate(kvec[:i+1]):
            q = k2 - k1
            el = np.exp(1j*q*xl)
            er = np.exp(1j*q*xr)
            Sreg[0][i,j] = el / (1/w + 1j*q)
            Sreg[0][j,i] = Sreg[0][i,j].conj()
            Sreg[2][i,j] = er / (1/w - 1j*q)
            Sreg[2][j,i] = Sreg[2][i,j].conj()
            if i != j:
                Sreg[1][i,j] = (er-el) / (1j*q)
                Sreg[1][j,i] = Sreg[1][i,j].conj()
            else:
                Sreg[1][i,i] = xr - xl

    return Sreg / normsq
#============================================================


#============================================================
def kin_tpw_1d(kvec, w, *, Sreg=None, xl=None, xr=None):
    '''
    Calculates the kinetic energy matrix among 1D tapered PWs.

    kvec:
      k points of each tPW.
    xl and xr:
      The positions of the left and right walls of the pure PW region.
    w:
      The 1/e width of the exponential tails of the tPWs.
    Sreg:
      A 3D array representing the overlap matrices among 1D tPWs in the left, middle
      (pure PW), and right intervals, respectively. It can be obtained by calling
      ovlp_tpw_1d. If not given, xl and xr must be given.

    Returns:
      The kinetic energy matrix in 1D tPW representation.
    '''

    if Sreg is None:
        if all([var is not None for var in (xl, xr, w)]):
            Sreg = ovlp_tpw_1d(kvec, xl, xr, w)
        else:
            raise ValueError('If Sreg is not given or is None, all of xl, xr, and w' +
                             'must be given.')
        
    T = \
        np.outer(1/2/w-1j*kvec, 1/2/w+1j*kvec) * Sreg[0] + \
        np.outer(kvec, kvec) * Sreg[1] + \
        np.outer(-1/2/w-1j*kvec, -1/2/w+1j*kvec) * Sreg[2]
    return T / 2
#============================================================


#============================================================
def dip_tpw_1d(kvec, xl, xr, w, Sreg=None):

    if Sreg is None:
        Sreg = ovlp_tpw_1d(kvec, xl, xr, w)

    normsq = xr - xl + 2*w
    dip = np.zeros((len(kvec),len(kvec)), dtype=complex)
    for i, k1 in enumerate(kvec):
        for j, k2 in enumerate(kvec[:i+1]):
            q = k2 - k1
            if i != j:
                a1 = 1 / (1/w + 1j*q)
                a2 = 1 / (-1/w + 1j*q)
                b = 1 / (1j*q)
                dip[i,j] = \
                    (xl * np.exp(1j*q*xl) * (a1-b) - \
                     xr * np.exp(1j*q*xr) * (a2-b)) / normsq
                dip[i,j] -= a1*Sreg[0][i,j] + b*Sreg[1][i,j] + a2*Sreg[2][i,j]
                dip[j,i] = dip[i,j].conj()
            else:
                dip[i,i] = (w*(xl+xr) + 0.5*(xr**2-xl**2)) / normsq
                dip[i,i] += w*(Sreg[2][i,i] - Sreg[0][i,i])
                 
    return dip
#============================================================


#============================================================
def momentum_tpw_1d(kvec, w, *, Sreg=None, xl=None, xr=None):

    if Sreg is None:
        if all([var is not None for var in (xl, xr, w)]):
            Sreg = ovlp_tpw_1d(kvec, xl, xr, w)
        else:
            raise ValueError('If Sreg is not given or is None, all of xl, xr, and w' +
                             'must be given.')

    nk = len(kvec)
    kfactor = np.outer(np.ones(nk), kvec)
    kfactor = (kfactor + kfactor.T) / 2

    return kfactor * np.sum(Sreg, axis=0)
#============================================================


#============================================================
def assemble_ks(kxvec, kyvec, kzvec, verb=0):
    '''
    Assembles a 3D k vector array from three 1D k vector arrays that corresponds to
    the x, y, and z components.
    '''
    
    if verb >= 1:
        print('Momentum intervals (kx, ky, kz) = %.6f, %.6f, %.6f'%
              (kxvec[1]-kxvec[0] if Nkx > 1 else 0.0,
               kyvec[1]-kyvec[0] if Nky > 1 else 0.0,
               kzvec[1]-kzvec[0] if Nkz > 1 else 0.0),
              ' a.u.', flush=True)

    kx1 = np.ones_like(kxvec)
    ky1 = np.ones_like(kyvec)
    kz1 = np.ones_like(kzvec)
    return np.hstack((np.kron(np.kron(kxvec,ky1),kz1)[:,None],
                      np.kron(np.kron(kx1,kyvec),kz1)[:,None],
                      np.kron(np.kron(kx1,ky1),kzvec)[:,None]))
#============================================================


#============================================================
def MO_transform(A_ao, cf):
    '''
    Transforms a full AO+tPW matrix into a full MO+tPW matrix using a set of MOs.
    '''
    
    nao, nmo = cf.shape
    nk = A_ao.shape[0] - nao
    nb = nmo + nk
    
    A_mo = np.zeros((nb,nb), dtype=complex)
    # Full-transform the MO diagonal block
    A_mo[:nmo,:nmo] = np.einsum('ij,jk,kl->il', cf.T, A_ao[:nao,:nao], cf, optimize=True)
    # Half-transform the upper off-diagonal block
    A_mo[:nmo,nmo:] = np.einsum('ij,jk->ik', cf.T, A_ao[:nao,nao:], optimize=True)
    # Half-transform the lower off-diagonal block
    A_mo[nmo:,:nmo] = A_mo[:nmo,nmo:].conj().T
    # Copy the tPW diagonal block
    A_mo[nmo:,nmo:] = A_ao[nao:,nao:].copy()

    return A_mo
#============================================================


#============================================================
def get_ovlp_cross_1d(c, alp, l, kvec, xl, xr, w):

    alp = alp[:,None]
    kvec = np.ravel(kvec)
    nprims = alp.shape[0]
    
    bt_L = 1j*kvec + 1/2/w
    z_L = -np.sqrt(alp)*(xl-c) + bt_L/2/np.sqrt(alp)    # z_L.shape = (nprims, len(kvec))
    E_L = np.exp(-alp*(xl-c)**2 + bt_L*xl)

    s_L = np.empty((nprims,len(kvec)), dtype=complex)
    s_L2 = 0.5 * np.sqrt(np.pi/alp) * E_L * erfcx(z_L)
    s_L1 = bt_L/2/alp * s_L1 - 1/2/alp * E_L
    


    bt_R = 1j*kvec - 1/2/w
    z_R = np.sqrt(alp)*(xr-c) - bt_R/2/np.sqrt(alp)    # z_R.shape = (nprims, len(kvec))
    E_R = np.exp(-alp*(xr-c)**2 + bt_R*xr)

    s_R = np.empty((nprims,len(kvec)), dtype=complex)
    s_R2 = 0.5 * np.sqrt(np.pi/alp) * E_R * erfcx(z_R)
    s_R1 = bt_R/2/alp * s_R1 + 1/2/alp * E_R
    

    
    
    for i in range(2,l+1):
        s_L[:] = bt_L/2/alp * s_L1 + (i-1)/2/alp * s_L2 - ((xl-c)**(i-1)*E_L)/2/alp
        S_L2[:] = s_L1.copy()
        S_L1[:] = s_L.copy()

        s_R[:] = bt_R/2/alp * s_R1 + (i-1)/2/alp * s_R2 + ((xr-c)**(i-1)*E_R)/2/alp
        S_R2[:] = s_R1.copy()
        S_R1[:] = s_R.copy()

        

        s[i,:,:] = s_L * np.exp(-xl/2/w) + s_0 + s_R * np.exp(xr/2/w)
    return
#============================================================


#============================================================
def get_ovlp_cross0(mol, kvec, xl, xr, w):

    mol = gto.M(atom="Ne 0 0 0", basis="ano-rcc", verbose=0)
    ao_meta = mol.ao_labels(fmt=None)
    sh_slices = mol.aoslice_nr_by_shell()  # [cgto0, cgto1, ao0, ao1]
    
    ao_records = []
    for sh in range(mol.nbas):
        atom_id = mol.bas_atom(sh)
        center = mol.atom_coord(atom_id)
        l = mol.bas_angular(sh)
        exps = mol.bas_exp(sh)
        ctr_coeff = mol.bas_ctr_coeff(sh)     # shape (n_prim, n_ctr)
        n_ctr = mol.bas_nctr(sh)
    
        _, _, ao0, ao1 = sh_slices[sh]
        n_ao_shell = ao1 - ao0
        n_comp = round(n_ao_shell / n_ctr)            # 2*l+1 (spherical) or (l+1)*(l+2)//2 (Cartesian)

        nprims = len(exps)   # or alternatively, nprims = ctr_coeff.shape[0]

        
        ss_x = get_ovlp_cross_1d(center, l, exps, kxvec, xlim[0], xlim[1], w)
        ss_y = get_ovlp_cross_1d(center, l, exps, kyvec, )
        ss_z = get_ovlp_cross_1d(center, l, exps, kzvec, )

        
        for c in range(n_ctr):
            col_coeff = ctr_coeff[:, c]         # exact contraction vector for this AO family
            for comp in range(n_comp):
                ao_idx = ao0 + c * n_comp + comp
                _, symbol, label = ao_meta[ao_idx]
                ao_records.append({
                    "ao_idx": ao_idx,
                    "shell": sh,
                    "ctr_col": c,
                    "comp": comp,
                    "atom_id": atom_id,
                    "symbol": symbol,
                    "label": label,
                    "center": center,
                    "l": l,
                    "exps": exps,
                    "coeff": col_coeff,
                })
    
    assert len(ao_records) == mol.nao

    return
#============================================================


#============================================================
def get_ovlp_cross(mol, pw_k, xlim, ylim, zlim, w):
    '''
    Compute the AO-PW overlap ``<G_a|P_k>`` matrix

    mol:
      PySCF mole object.
    pw_k:
      The k vectors arranged into rows (there are three columns with each row
      corresponding to a particular k vector).
    xlim, ylim, zlim:
      Each is a tuple of two elements that defines the volume of the pure PW region.
    w:
      The 1/e width of the exponential tails of the tPWs.
    
    Returns:
      AO-PW overlaps matrix with shape (nao, npw).
    '''
    
    Volume = (xlim[1]-xlim[0]+2*w) * (ylim[1]-ylim[0]+2*w) * (zlim[1]-zlim[0]+2*w)
    if INTS_ALGO == 'xa':
        return aopw_xa.ao_pw_ovlp(mol, pw_k) / np.sqrt(Volume)
    elif INTS_ALGO == 'xn':
        with aopw_xn.prepare(mol) as opt:
            return aopw_xn.ovlp(mol, pw_k, opt=opt).T / np.sqrt(Volume)
    elif INTS_ALGO == 'tpw':
        return get_ovlp_cross0()
#============================================================


#============================================================
def get_ovlp_tpw(kxvec, kyvec, kzvec, xlim, ylim, zlim, w):
    Sx_tpw = np.sum( ovlp_tpw_1d(kxvec, xlim[0], xlim[1], w), axis=0 )
    Sy_tpw = np.sum( ovlp_tpw_1d(kyvec, ylim[0], ylim[1], w), axis=0 )
    Sz_tpw = np.sum( ovlp_tpw_1d(kzvec, zlim[0], zlim[1], w), axis=0 )

    return np.kron(np.kron(Sx_tpw, Sy_tpw), Sz_tpw)     # kz changes first, then ky, then kx.
#============================================================


#============================================================
def get_ovlp(mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, cf=None):
    '''
    Computes the overlap matrix among AOs+tPWs.

    mol:
      PySCF mole object.
    kxvec, kyvec, kzvec:
      The x, y, and z components of the k vectors of the tPWs.
    xlim, ylim, zlim:
      Each is a tuple of two elements that defines the volume of the pure PW region.
    w:
      The 1/e width of the exponential tails of the tPWs.
    cf:
      MO coefficients, if provided, the AO parts of the matrix are transformed into
      its MO representation.

    Return:
      The overlap matrix among AOs+tPWs. The first nao rows (columns) corresponds to
      the AOs, and the remaining rows (columns) to the tPWs.
    '''
    
    nao = mol.nao
    pw_k = assemble_ks(kxvec, kyvec, kzvec)
    nb = nao + len(pw_k)
    S = np.zeros((nb,nb), dtype=complex)

    S[:nao, :nao] = mol.intor('int1e_ovlp_sph')

    S[:nao, nao:] = get_ovlp_cross(mol, pw_k, xlim, ylim, zlim, w)
    S[nao:, :nao] = S[:nao, nao:].conj().T
    
    S[nao:, nao:] = get_ovlp_tpw(kxvec, kyvec, kzvec, xlim, ylim, zlim, w)

    if cf is not None:
        return MO_transform(S, cf)   # The MO diag block should be an identity matrix since MOs are orthonormal.
    else:
        return S
#============================================================


#============================================================
def get_kin_cross_cart(mol, pw_k, xlim, ylim, zlim, w):
    '''
    Computes the Cartesian components of the kinetic energy matrix between AOs and
    PWs, i.e. <G_a|T_i|P_k> where i=x,y,z. Summing these three component matrices
    yields an identical matrix as that returned by get_kin_cross.

    mol:
      PySCF mole object.
    pw_k:
      The k vectors arranged into rows (there are three columns with each row
      corresponding to a particular k vector).
    xlim, ylim, zlim:
      Each is a tuple of two elements that defines the volume of the pure PW region.
    w:
      The 1/e width of the exponential tails of the tPWs.

    Returns:
      The kinetic energy matrices between AOs and PWs. The shape is (3,nao,npw), with
      the first dimension associated to the Cartesian components of the kinetic
      energy operator.
    '''
    
    S_cross = get_ovlp_cross(mol, pw_k, xlim, ylim, zlim, w)
    nao = mol.nao
    return np.array( [np.outer(np.ones(nao), pw_k[:,i]**2/2) * S_cross for i in range(3)] )
#============================================================


#============================================================
def get_kin_cross(mol, pw_k, xlim, ylim, zlim, w):
    '''
    Compute the AO-PW kinetic energy ``<G_a|T|P_k>`` matrix

    mol:
      PySCF mole object.
    pw_k:
      The k vectors arranged into rows (there are three columns with each row
      corresponding to a particular k vector).
    xlim, ylim, zlim:
      Each is a tuple of two elements that defines the volume of the pure PW region.
    w:
      The 1/e width of the exponential tails of the tPWs.
    
    Returns:
        AO-PW kinetic energy matrix with shape (nao, npw).
    '''
    
    Volume = (xlim[1]-xlim[0]+2*w) * (ylim[1]-ylim[0]+2*w) * (zlim[1]-zlim[0]+2*w)
    if INTS_ALGO == 'xa':
        pw_kin = 0.5 * np.einsum("pi,pi->p", pw_k, pw_k)
        return aopw_xa.ao_pw_ovlp(mol, pw_k) * pw_kin[None,:] / np.sqrt(Volume)
    elif INTS_ALGO == 'xn':
        with aopw_xn.prepare(mol) as opt:
            return aopw_xn.kin(mol, pw_k, opt=opt).T / np.sqrt(Volume)
#============================================================


#============================================================
def get_kin_tpw_cart(kxvec, kyvec, kzvec, xlim, ylim, zlim, w, Sx=None, Sy=None, Sz=None):
    '''
    Computes the Cartesian components of the kinetic energy matrix among tPWs, i.e.
    <P_k|T_i|P_l> where i=x,y,z. Summing these three component matrices
    yields an identical matrix as that returned by get_kin_tpw.

    mol:
      PySCF mole object.
    kxvec, kyvec, kzvec:
      The x, y, and z components of the k vectors of the tPWs.
    xlim, ylim, zlim:
      Each is a tuple of two elements that defines the volume of the pure PW region.
    w:
      The 1/e width of the exponential tails of the tPWs.
    Sx, Sy, Sz:
      The region-resolved overlap matrices among the x, y, and z parts of the tPWs, 
      respectively. They can be calculated using ovlp_tpw_1d.

    Returns:
      The kinetic energy matrices among tPWs. The shape is (3,npw,npw), with
      the first dimension associated to the Cartesian components of the kinetic
      energy operator.
    '''
    
    if Sx is None:
        Sx = ovlp_tpw_1d(kxvec, xlim[0], xlim[1], w)
    Tx_tpw = kin_tpw_1d(kxvec, w, Sreg=Sx)
    Sx = np.sum(Sx, axis=0)   # ATT: Sx is now summed.

    if Sy is None:
        Sy = ovlp_tpw_1d(kyvec, ylim[0], ylim[1], w)
    Ty_tpw = kin_tpw_1d(kyvec, w, Sreg=Sy)
    Sy = np.sum(Sy, axis=0)   # ATT: Sy is now summed.

    if Sz is None:
        Sz = ovlp_tpw_1d(kzvec, zlim[0], zlim[1], w)
    Tz_tpw = kin_tpw_1d(kzvec, w, Sreg=Sz)
    Sz = np.sum(Sz, axis=0)   # ATT: Sz is now summed.
    
    return np.array([
        np.kron(np.kron(Tx_tpw, Sy), Sz),
        np.kron(np.kron(Sx, Ty_tpw), Sz),
        np.kron(np.kron(Sx, Sy), Tz_tpw) ])
#============================================================


#============================================================
def get_kin_tpw(kxvec, kyvec, kzvec, xlim, ylim, zlim, w, Sx=None, Sy=None, Sz=None):
    '''
    Computes the Cartesian components of the kinetic energy matrix among tPWs, i.e.
    <P_k|T|P_l>.

    kxvec, kyvec, kzvec:
      The x, y, and z components of the k vectors of the tPWs.
    xlim, ylim, zlim:
      Each is a tuple of two elements that defines the volume of the pure PW region.
    w:
      The 1/e width of the exponential tails of the tPWs.
    Sx, Sy, Sz:
      The region-resolved overlap matrices among the x, y, and z parts of the tPWs, 
      respectively. They can be calculated using ovlp_tpw_1d.

    Returns:
      The kinetic energy matrix among tPWs.
    '''

    return np.sum(get_kin_tpw_cart(kxvec, kyvec, kzvec, xlim, ylim, zlim, w, Sx, Sy, Sz), axis=0)
#============================================================


#============================================================
def get_kin_cart(mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, Sx=None, Sy=None, Sz=None, cf=None):
    '''
    Computes the Cartesian components of the kinetic energy matrix among AOs+tPWs.
    Summing these three component matrices yields an identical matrix as that
    returned by get_kin.

    mol:
      PySCF mole object.
    kxvec, kyvec, kzvec:
      The x, y, and z components of the k vectors of the tPWs.
    xlim, ylim, zlim:
      Each is a tuple of two elements that defines the volume of the pure PW region.
    w:
      The 1/e width of the exponential tails of the tPWs.
    cf:
      MO coefficients, if provided, the AO parts of the matrix are transformed into
      its MO representation.
    Sx, Sy, Sz:
      The region-resolved overlap matrices among the x, y, and z parts of the tPWs,
      respectively. They can be calculated using ovlp_tpw_1d.

    Return:
      The kinetic energy matrices among AOs+tPWs. The shape is (3,nao+npw,nao+npw),
      with the first dimension associated to the Cartesian components of the kinetic
      energy operator. For the 2nd and 3rd dimensions, the first nao rows (columns)
      corresponds to the AOs, and the remaining rows (columns) to the tPWs.
    '''

    nao = mol.nao
    pw_k = assemble_ks(kxvec, kyvec, kzvec)
    nb = nao + len(pw_k)
    T = np.zeros((3,nb,nb), dtype=complex)

    T[:, :nao, :nao] = - np.array( [mol.intor('int1e_ipipovlp', comp=9).reshape(3, 3, nao, nao)[i,i,:,:]
                                    for i in range(3)] ) / 2
    #^^ ip is nabla, not -i.nabla, which is the momentum. Hence ipip needs a -1 to become pp.

    T[:, :nao, nao:] = get_kin_cross_cart(mol, pw_k, xlim, ylim, zlim, w)
    T[:, nao:, :nao] = T[:, :nao, nao:].conj().transpose(0, 2, 1)

    T[:, nao:, nao:] = get_kin_tpw_cart(kxvec, kyvec, kzvec, xlim, ylim, zlim, w, Sx, Sy, Sz)

    if cf is not None:
        return np.array( [MO_transform(T_ao, cf) for T_ao in T] )
    else:
        return T
#============================================================


#============================================================
def get_kin(mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, Sx=None, Sy=None, Sz=None, cf=None):
    '''
    Computes the kinetic energy matrix among AOs+tPWs.

    mol:
      PySCF mole object.
    kxvec, kyvec, kzvec:
      The x, y, and z components of the k vectors of the tPWs.
    xlim, ylim, zlim:
      Each is a tuple of two elements that defines the volume of the pure PW region.
    w:
      The 1/e width of the exponential tails of the tPWs.
    cf:
      MO coefficients, if provided, the AO parts of the matrix are transformed into
      its MO representation.

    Return:
      The kinetic energy matrix among AOs+tPWs. The first nao rows (columns)
      corresponds to the AOs, and the remaining rows (columns) to the tPWs.
    '''
    
    nao = mol.nao
    pw_k = assemble_ks(kxvec, kyvec, kzvec)
    nb = nao + len(pw_k)
    T = np.zeros((nb,nb), dtype=complex)

    T[:nao, :nao] = mol.intor('int1e_kin_sph')

    T[:nao, nao:] = get_kin_cross(mol, pw_k, xlim, ylim, zlim, w)
    T[nao:, :nao] = T[:nao, nao:].conj().T

    T[nao:, nao:] = get_kin_tpw(kxvec, kyvec, kzvec, xlim, ylim, zlim, w, Sx, Sy, Sz)

    if cf is not None:
        return MO_transform(T, cf)
    else:
        return T
#============================================================


#============================================================
def get_vnuc_cross(mol, pw_k, xlim, ylim, zlim, w):
    '''
    Compute the AO-PW nuclear attraction ``<G_a|V_{nuc}|P_k>`` matrix

    mol:
      PySCF mole object.
    pw_k:
      The k vectors arranged into rows (there are three columns with each row
      corresponding to a particular k vector).
    xlim, ylim, zlim:
      Each is a tuple of two elements that defines the volume of the pure PW region.
    w:
      The 1/e width of the exponential tails of the tPWs.
    
    Returns:
        AO-PW nuclear attraction matrix with shape (nao, npw).
    '''
    
    Volume = (xlim[1]-xlim[0]+2*w) * (ylim[1]-ylim[0]+2*w) * (zlim[1]-zlim[0]+2*w)
    if INTS_ALGO == 'xa':
        return aopw_xa.ao_pw_pot(mol, pw_k) / np.sqrt(Volume)
    elif INTS_ALGO == 'xn':
        with aopw_xn.prepare(mol) as opt:
            return aopw_xn.nuc(mol, pw_k, opt=opt).T / np.sqrt(Volume)
#============================================================


#============================================================
def get_vnuc_tpw_ctr(Zn, c, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, N, lbound=0.0, 
                     nu=4, nu0=6, nfactor=1.0, rtol0=1e-10, atol0=1e-10, larget=True):


    nkx = len(kxvec)
    nky = len(kyvec)
    nkz = len(kzvec)

    #==== Determine the upperbound for the Chebyshev expansion ====#
    widths = \
        (1/abs(c[0]-xlim[0]), 1/abs(c[0]-xlim[1]),
         1/abs(c[1]-ylim[0]), 1/abs(c[1]-ylim[1]),
         1/abs(c[2]-zlim[0]), 1/abs(c[2]-zlim[1]))
    ubound = nu * max(widths)

    
    scalex = ( (c[0] - xlim[0])**2, (c[0] - xlim[1])**2, 0.0 )
    scaley = ( (c[1] - ylim[0])**2, (c[1] - ylim[1])**2, 0.0 )
    scalez = ( (c[2] - zlim[0])**2, (c[2] - zlim[1])**2, 0.0 )

    #==== Build Gaussian moment tensor ====#
    Jn = np.zeros((3,3,3,N+1))
    for i in range(3):
        for j in range(3):
            for k in range(3):

                exp_scale = scalex[i] + scaley[j] + scalez[k]
                if any([jj != 2 for jj in (i,j,k)]):
                    Jn[i,j,k,:] = pwcb.get_gauss_moment(2/(ubound-lbound), (ubound+lbound)/(ubound-lbound),
                                                   np.sqrt(exp_scale), N)
                

    c_eye = np.eye(N+1)
    tx = np.zeros((N+1,N+1))
    for i in range(N+1):
        tx[i,:i+1] = np.polynomial.chebyshev.cheb2poly(c_eye[i,:])
    ty = tx
    tz = tx
    cf_3t = pwcb.get_sum_ttt(tx, ty, tz)


    prefactor = - Zn * 2 / np.sqrt(np.pi) / nfactor
    V = np.zeros((nkx*nky*nkz, nkx*nky*nkz), dtype=complex)
    for i1, kx1 in enumerate(kxvec):
        for j1, ky1 in enumerate(kyvec):
            for k1, kz1 in enumerate(kzvec):
                I1 = i1*nky*nkz + j1*nkz + k1

                #print(i1,j1,k1, flush=True)
                for i2, kx2 in enumerate(kxvec):
                    for j2, ky2 in enumerate(kyvec):
                        for k2, kz2 in enumerate(kzvec):
                            I2 = i2*nky*nkz + j2*nkz + k2

                            if I1 >= I2:
                                if i1 != i2 or j1 != j2 or k1 != k2:
                                    q = np.array([kx2 - kx1, ky2 - ky1, kz2 - kz1])
                                    ccx = pwcb.get_coeff_LR_cb(c[0], q[0], w, xlim[0], xlim[1], N,
                                                               lbound, ubound)
                                    ccy = pwcb.get_coeff_LR_cb(c[1], q[1], w, ylim[0], ylim[1], N,
                                                               lbound, ubound)
                                    ccz = pwcb.get_coeff_LR_cb(c[2], q[2], w, zlim[0], zlim[1], N,
                                                               lbound, ubound)
                                    
                                    smallt_part = pwcb.vnuc_elm_tsmall(Jn, i1==i2, ccx, j1==j2, 
                                                                  ccy, k1==k2, ccz, cf_3t)
                                    if larget:
                                        larget_part = 2 * np.sqrt(np.pi**3) * \
                                            np.exp(1j*np.dot(q,c)) / np.linalg.norm(q)**2
                                    else:
                                        larget_part = complex(0.0, 0.0)
                                else:
                                    smallt_part = complex(0.0, 0.0)
                                    larget_part = pwcb.vnuc_elm_q0(c, xlim, ylim, zlim, w, nu=nu0, 
                                                              atol=atol0, rtol=rtol0)
                                V[I1, I2] = prefactor * (larget_part + smallt_part)
                                V[I2, I1] = np.conj(V[I1,I2])

    #for i in range(2*nkx-1):
    #    for j in range(2*nky-1):
    #        for k in range(2*nkz-1):
    #
    #            for K1 in range(nK):
    #                V[K1, K1] = V[k1, k1]
    #
    #        for J1 in range(nJ):
    #            V[J1:J2, J1:J2] = V[j1:j2, j1:j2]
    #
    #
    #    for I1 in range(nI):
    #        V[I1:I2, I1:I2] = V[i1:i2, i1:i2]

    return V
#============================================================


#============================================================
def get_vnuc_tpw(mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, N, nu=4, nu0=6, 
                 rtol0=1E-10, atol0=1E-10):


    Volume = (xlim[1]-xlim[0]+2*w) * (ylim[1]-ylim[0]+2*w) * (zlim[1]-zlim[0]+2*w)
    nkx = len(kxvec)
    nky = len(kyvec)
    nkz = len(kzvec)

    V = np.zeros((nkx*nky*nkz, nkx*nky*nkz), dtype=complex)
    for i in range(mol.natm):
        c = mol.atom_coord(i)
        Zn = mol.atom_charge(i)
        V += get_vnuc_tpw_ctr(Zn, c, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, N, lbound=0.0,
                              nu=nu, nu0=nu0, nfactor=Volume, rtol0=rtol0, atol0=atol0,
                              larget=True)
    
    return V
#============================================================


#=====================================================================
def get_vnuc_3dtp(Zn, c, k1, k2, xlim, ylim, zlim, w, xgridl, ygridl, zgridl, Nx, Ny, Nz):

    def _eval_1d_tpw_ovlp(q, lim:tuple, w0, grids):
        f = np.zeros(len(grids), dtype=complex)
        for i, x0 in enumerate(grids):
            if x0 < lim[0]:
                A = np.exp((x0-lim[0])/2/w0)
            elif x0 >= lim[0] and x0 <= lim[1]:
                A = 1.0
            else:
                A = np.exp(-(x0-lim[1])/2/w0)
            f[i] = A**2 * np.exp(1j*q*x0) / (lim[1]-lim[0]+2*w0)
        return f

    xgrids = np.linspace(xgridl[0], xgridl[1], Nx)
    tpwx = _eval_1d_tpw_ovlp(k2[0]-k1[0], xlim, w, xgrids)
    ygrids = np.linspace(ygridl[0], ygridl[1], Ny)
    tpwy = _eval_1d_tpw_ovlp(k2[1]-k1[1], ylim, w, ygrids)
    zgrids = np.linspace(zgridl[0], zgridl[1], Nz)
    tpwz = _eval_1d_tpw_ovlp(k2[2]-k1[2], zlim, w, zgrids)

    dx = xgrids[1] - xgrids[0]
    dy = ygrids[1] - ygrids[0]
    dz = zgrids[1] - zgrids[0]
    dV = dx * dy * dz

    intgl = complex(0.0, 0.0)
    for i, x0 in enumerate(xgrids):
        print(i, intgl, flush=True)
        for j, y0 in enumerate(ygrids):
            for k, z0 in enumerate(zgrids):
                rpos = np.abs([x0, y0, z0])
                vnuc = -Zn / np.linalg.norm(rpos - c)
                intgl += dV * tpwx[i] * tpwy[j] * tpwz[k] * vnuc
        
    return intgl
#=====================================================================


#============================================================
def get_vnuc(mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, cf=None, Napp=10, nu=4, nu0=6, 
             rtol0=1E-10, atol0=1E-10):
    '''
    Computes the nuclear attraction matrix among AOs+tPWs.

    mol:
      PySCF mole object.
    kxvec, kyvec, kzvec:
      The x, y, and z components of the k vectors of the tPWs.
    xlim, ylim, zlim:
      Each is a tuple of two elements that defines the volume of the pure PW region.
    w:
      The 1/e width of the exponential tails of the tPWs.
    cf:
      MO coefficients, if provided, the AO parts of the matrix are transformed into
      its MO representation.

    Return:
      The nuclear attraction matrix among AOs+tPWs. The first nao rows (columns)
      corresponds to the AOs, and the remaining rows (columns) to the tPWs.
    '''

    nao = mol.nao
    pw_k = assemble_ks(kxvec, kyvec, kzvec)
    nb = nao + len(pw_k)
    V = np.zeros((nb,nb), dtype=complex)

    V[:nao, :nao] = mol.intor('int1e_nuc_sph')

    V[:nao, nao:] = get_vnuc_cross(mol, pw_k, xlim, ylim, zlim, w)
    V[nao:, :nao] = V[:nao, nao:].conj().T

    V[nao:, nao:] = get_vnuc_tpw(mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, Napp,
                                 nu=nu, nu0=nu0, rtol0=rtol0, atol0=atol0)

    if cf is not None:
        return MO_transform(V, cf)
    else:
        return V
#============================================================


#============================================================
def get_v2e(mol, pw_k, xlim, ylim, zlim, w, types, cf=None):

    '''
    Computes 2-electron integrals of the type:
      1) bbbb, which gives (G_a G_b|G_c G_d), or
      2) kbbb, which gives (P_k G_a|G_b G_c)
    where P_k is a tPW and G_a is a GTO.

    pw_k:
      The k vectors arranged into rows (there are three columns with each row
      corresponding to a particular k vector).
    xlim, ylim, zlim:
      Each is a tuple of two elements that defines the volume of the pure PW region.
    w:
      The 1/e width of the exponential tails of the tPWs.
    cf:
      MO coefficients, if provided, the AO parts of the integrals are transformed into
      its MO representation.
    types:
      A 1D array-like object with elements 'bbbb' or 'kbbb'. It specifies which integral types
      are requested.

    Return:
      A dictionary with elements corresponding to a particular integral type, 'bbbb' or 'kbbb'.
      The dicionary value for all integral types is a list of independent INT2e objects ordered
      so that the 4-th index runs the fastest, then the 3rd, then the 2nd, and finally the 1st.
      For the 'bbbb' and 'kbbb' types, the list contains npair*(npair+1)/2 and nk*nmo*npair
      elements, respectively, where npair=nmo*(nmo+1)/2, nk is the number of k vectors in pw_k, 
      nmo is the number of AOs (or MOs).
    '''
    
    nao = mol.nao
    nk = len(pw_k)
    Volume = (xlim[1]-xlim[0]+2*w) * (ylim[1]-ylim[0]+2*w) * (zlim[1]-zlim[0]+2*w)
    types = list(set(types))
    
    g2e = {}
    for i, v2e_type in enumerate(types):
        if v2e_type == 'bbbb':
            # For the bbbb type, the 2e integrals are calculated through PySCF.
            if cf is None:
                nmo = mol.nao
                #OLD aopw_xa.int_2e(mol, pw_k, set(['bbbb']))
                mmmm = mol.intor('int2e_sph', aosym="s8")
                #^^ mmmm is a vector of size npair*(npair+1)/2, where npair=nmo*(nmo+1)/2.
                #Only the independent elements according to PySCF symmetry 's8' are stored
                #in mmmm. 
            else:
                nmo = cf.shape[1]
                mmmm = ao2mo.kernel(mol, cf, intor='int2e_sph')
                #^^ mmmm is a square matrix of size npair x npair, where npair=nmo*(nmo+1)/2,
                # which corresponds to PySCF's 's4' symmetry.
            g2e['bbbb'] = []
            nu = 0
            for p in range(nmo):
                for q in range(p+1):
                    pq = round(p*(p+1)/2) + q
                    for r in range(nmo):
                        for s in range(r+1):
                            rs = round(r*(r+1)/2) + s

                            if pq >= rs:
                                if cf is None:
                                    g2e['bbbb'].append(INT2e((p, q, r, s), mmmm[nu]))
                                else:
                                    g2e['bbbb'].append(INT2e((p, q, r, s), mmmm[pq,rs]))
                                nu += 1

        elif v2e_type == 'kbbb':
            # For the kbbb type, the 2e integrals are calculated through either xa or xn codes.
            if INTS_ALGO == 'xa':
                g2e['kbbb'] = aopw_xa.int_2e(mol, pw_k, set(['kbbb']), pw_norm=1/np.sqrt(Volume))
                #^^ int_2e returns (P_k G_a|G_b G_c) in an unsorted list.
            elif INTS_ALGO == 'xn':
                with aopw_xn.prepare(mol) as opt:
                    bkbb = aopw_xn.gpgg(mol, pw_k, opt=opt)          
                    #^^ gpgg returns (G_a P_k|G_b G_c) with shape (nk, nao, nao, nao),
                    # but we want (P_k G_a|G_b G_c) in a list.
                g2e['kbbb'] = []
                for k in range(nk):
                    for p in range(nao):
                        for q in range(nao):
                            for r in range(q+1):
                                g2e['kbbb'].append(INT2e((nao+k, p, q, r),
                                                         bkbb[k,p,q,r].conj()/np.sqrt(Volume)))
            sortid = aopw_xa.sort_kbbb(g2e['kbbb'], nao)
            if cf is None:
                g2e['kbbb'] = [g2e['kbbb'][i] for i in sortid]
            else:
                g2e['kbbb'] = aopw_xa.int2e_ao2mo_kbbb(cf, [g2e['kbbb'][i] for i in sortid],
                                                       len(pw_k))
        else:
            raise ValueError("Only 'bbbb' and 'kbbb' integral types are currently " +
                             "supported by get_v2e.")

    return g2e
#============================================================


#============================================================
def get_momentum_cross(mol, pw_k, xlim, ylim, zlim, w):
    '''
    Compute the AO-PW overlap ``<G_a|P_i|P_k>`` matrix for i=x,y,z.

    mol:
      PySCF mole object.
    pw_k:
      The k vectors arranged into rows (there are three columns with each row
      corresponding to a particular k vector).
    xlim, ylim, zlim:
      Each is a tuple of two elements that defines the volume of the pure PW region.
    w:
      The 1/e width of the exponential tails of the tPWs.
    
    Returns:
        AO-PW momentum matrices with shape (3,nao,npw).
    '''

    S_cross = get_ovlp_cross(mol, pw_k, xlim, ylim, zlim, w)
    nao = mol.nao
    return np.array( [np.outer(np.ones(nao), pw_k[:,i]) * S_cross for i in range(3)] )
#============================================================


#============================================================
def get_momentum_tpw(kxvec, kyvec, kzvec, xlim, ylim, zlim, w, S_tpw=None):

    pw_k = assemble_ks(kxvec, kyvec, kzvec)
    nk = len(pw_k)
    if S_tpw is None:
        S_tpw = get_ovlp_tpw(kxvec, kyvec, kzvec, xlim, ylim, zlim, w)
    kfactor = np.zeros((3,nk,nk))
    for i in range(3):
        kfactor[i] = np.outer(np.ones(nk), pw_k[:,i])
        kfactor[i] = (kfactor[i] + kfactor[i].T) / 2
    
    return np.array( [kfactor[i]*S_tpw for i in range(3)] )
#============================================================


#============================================================
def get_momentum(mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, S_tpw=None, cf=None):
    '''
    Computes the momentum matrices among AOs+tPWs.

    mol:
      PySCF mole object.
    kxvec, kyvec, kzvec:
      The x, y, and z components of the k vectors of the tPWs.
    xlim, ylim, zlim:
      Each is a tuple of two elements that defines the volume of the pure PW region.
    w:
      The 1/e width of the exponential tails of the tPWs.
    cf:
      MO coefficients, if provided, the AO parts of the matrix are transformed into
      its MO representation.

    Return:
      The momentum matrices among AOs+tPWs. The shape is (3,nao+npw,nao+npw), with
      the first dimension associated to the Cartesian components of the momentum
      operator. For the 2nd and 3rd dimensions, the first nao rows (columns)
      corresponds to the AOs, and the remaining rows (columns) to the tPWs.
    '''
    
    nao = mol.nao
    pw_k = assemble_ks(kxvec, kyvec, kzvec)
    nb = nao + len(pw_k)
    P = np.zeros((3,nb,nb), dtype=complex)

    P[:, :nao, :nao] = -1j * mol.intor('int1e_ipovlp')

    P[:, :nao, nao:] = get_momentum_cross(mol, pw_k, xlim, ylim, zlim, w)
    P[:, nao:, :nao] = P[:, :nao, nao:].conj().transpose(0,2,1)

    P[:, nao:, nao:] = get_momentum_tpw(kxvec, kyvec, kzvec, xlim, ylim, zlim, w, S_tpw)

    if cf is not None:
        return np.array( [MO_transform(P_ao, cf) for P_ao in P] )
    else:
        return P
#============================================================


#============================================================
def get_dip_cross(mol, pw_k, xlim, ylim, zlim, w):
    '''
    Compute the AO-PW overlap ``<G_a|d|P_k>`` matrix for d=x,y,z.

    mol:
      PySCF mole object.
    pw_k:
      The k vectors arranged into rows (there are three columns with each row
      corresponding to a particular k vector).
    xlim, ylim, zlim:
      Each is a tuple of two elements that defines the volume of the pure PW region.
    w:
      The 1/e width of the exponential tails of the tPWs.
    
    Returns:
        AO-PW dipole matrices with shape (3,nao,npw).
    '''

    Volume = (xlim[1]-xlim[0]+2*w) * (ylim[1]-ylim[0]+2*w) * (zlim[1]-zlim[0]+2*w)
    if INTS_ALGO == 'xa':
        return aopw_xa.ao_pw_dipole(mol, pw_k) / np.sqrt(Volume)
    elif INTS_ALGO == 'xn':
        with aopw_xn.prepare(mol) as opt:
            #vv aopw_xn.dipole returns (nk,3,nao) while we want (3,nao,nk).
            return aopw_xn.dipole(mol, pw_k, opt=opt).transpose(1,2,0) / np.sqrt(Volume)
#============================================================


#============================================================
def get_dip_tpw(kxvec, kyvec, kzvec, xlim, ylim, zlim, w, Sx=None, Sy=None, Sz=None):

    '''
    Computes the Cartesian components of the dipole matrix among tPWs, i.e.
    <P_k|D_i|P_l> where i=x,y,z.

    mol:
      PySCF mole object.
    kxvec, kyvec, kzvec:
      The x, y, and z components of the k vectors of the tPWs.
    xlim, ylim, zlim:
      Each is a tuple of two elements that defines the volume of the pure PW region.
    w:
      The 1/e width of the exponential tails of the tPWs.
    Sx, Sy, Sz:
      The region-resolved overlap matrices among the x, y, and z parts of the tPWs, 
      respectively. They can be calculated using ovlp_tpw_1d.

    Returns:
      The dipole matrices among tPWs. The shape is (3,npw,npw), with the first
      dimension associated to the Cartesian components of the dipole operator.
    '''
    
    if Sx is None:
        Sx = ovlp_tpw_1d(kxvec, xlim[0], xlim[1], w)
    Dx_tpw = dip_tpw_1d(kxvec, xlim[0], xlim[1], w, Sreg=Sx)
    Sx = np.sum(Sx, axis=0)   # ATT: Sx is now summed.

    if Sy is None:
        Sy = ovlp_tpw_1d(kyvec, ylim[0], ylim[1], w)
    Dy_tpw = dip_tpw_1d(kyvec, ylim[0], ylim[1], w, Sreg=Sy)
    Sy = np.sum(Sy, axis=0)   # ATT: Sy is now summed.

    if Sz is None:
        Sz = ovlp_tpw_1d(kzvec, zlim[0], zlim[1], w)
    Dz_tpw = dip_tpw_1d(kzvec, zlim[0], zlim[1], w, Sreg=Sz)
    Sz = np.sum(Sz, axis=0)   # ATT: Sz is now summed.

    return np.array([
        np.kron(np.kron(Dx_tpw, Sy), Sz),
        np.kron(np.kron(Sx, Dy_tpw), Sz),
        np.kron(np.kron(Sx, Sy), Dz_tpw) ])
#============================================================


#============================================================
def get_dip(mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, S_tpw=None, cf=None):
    '''
    Computes the dipole component matrices among AOs+tPWs.

    mol:
      PySCF mole object.
    kxvec, kyvec, kzvec:
      The x, y, and z components of the k vectors of the tPWs.
    xlim, ylim, zlim:
      Each is a tuple of two elements that defines the volume of the pure PW region.
    w:
      The 1/e width of the exponential tails of the tPWs.
    cf:
      MO coefficients, if provided, the AO parts of the matrix are transformed into
      its MO representation.

    Return:
      The dipole matrices among AOs+tPWs. The shape is (3,nao+npw,nao+npw), with
      the first dimension associated to the Cartesian components of the dipole
      operator. For the 2nd and 3rd dimensions, the first nao rows (columns)
      corresponds to the AOs, and the remaining rows (columns) to the tPWs.
    '''
    
    nao = mol.nao
    pw_k = assemble_ks(kxvec, kyvec, kzvec)
    nb = nao + len(pw_k)
    D = np.zeros((3,nb,nb), dtype=complex)

    D[:, :nao, :nao] = mol.intor('int1e_r_sph', comp=3)

    D[:, :nao, nao:] = get_dip_cross(mol, pw_k, xlim, ylim, zlim, w)
    D[:, nao:, :nao] = D[:, :nao, nao:].conj().transpose(0,2,1)

    D[:, nao:, nao:] = get_dip_tpw(kxvec, kyvec, kzvec, xlim, ylim, zlim, w, S_tpw)

    if cf is not None:
        return np.array( [MO_transform(D_ao, cf) for D_ao in D] )
    else:
        return D
#============================================================


#============================================================
def projected_tpw(mol, pw_k, xlim, ylim, zlim, w, cf, verb=0):

    if verb >= 1:
        print(f'Computing <a|k> integrals with nAO = {mol.nao} and nPW = {len(pw_k)}. ' + 
              'Please wait ...', flush=True)
    S_cross_ao = get_ovlp_cross(mol, pw_k, xlim, ylim, zlim, w)

    #return -1 * np.einsum('ij, ik -> jk', cf, S_cross_ao, optimize=True)
    return -1 * cf.T @ S_cross_ao
#============================================================


#============================================================
def get_binom(max_order):
    c = np.zeros(max_order+1)
    c[0] = 1.0
    for i in range(1, max_order+1):
        c[i] = -(2*i-1) / (2*i) * c[i-1]

    return c
#============================================================

#============================================================
def get_symm_X(S, max_order=10, tol=1E-10, enforce=True):
    '''
    Calculates the transformation matrix in the symmetric orthogonalization method using
    matrix iteration.
    '''

    cc = get_binom(max_order)    
    norm = np.sqrt(np.diag(S))
    S_norm = np.diag(1/norm) @ S @ np.diag(1/norm)
    
    X = np.eye(S_norm.shape[0], dtype=complex)
    E = S_norm - np.eye(S_norm.shape[0])
    correction = E.copy()
    for i in range(1,max_order+1):
        error_series = np.linalg.norm(cc[i]*correction)
        error_ortho = np.linalg.norm(X.conj().T @ S_norm @ X - np.eye(S_norm.shape[0]))
        #debug print("%4d %15.8e %15.8e %15.8e" % (i, cc[i], error_series, error_ortho), flush=True)
        isconv = error_series < tol and error_ortho < tol
        if isconv:
            break
        X += cc[i] * correction
        correction = correction @ E
        

    conv_msg = 'Matrix iteration has reached the specified limit but convergence ' + \
            'has not been attained.'
    if enforce:
        assert isconv, 'ERROR: ' + conv_msg + '\n' + \
            f'Series error = {error_series:.6e} and orthogonalization error = {error_ortho:.6e}.'
    else:
        if not isconv: print('WARNING: ' + conv_msg)
        
    return X
#============================================================


#============================================================
def orthogonalized_tpw(ortho, e_proj, canon_thr=1E-4, verb=0, *, S_tpw=None, kxvec=None, 
                       kyvec=None, kzvec=None, xlim=None, ylim=None, zlim=None, w=None,
                       legacy=False, max_order=10, tol=1E-10, exact=False):

    if verb >= 1:
        print(f'Performing canonical orthogonalization of projected PWs. Please wait ...',
          flush=True)
        
    nmo, nk = e_proj.shape

    if S_tpw is None:
        if all([var is not None for var in (kxvec, kyvec, kzvec, xlim, ylim, zlim, w)]):
            time0 = time.time()
            S_tpw = get_ovlp_tpw(kxvec, kyvec, kzvec, xlim, ylim, zlim, w)
            print('S_tpw elapsed time = %.3f s' % (time.time() - time0), flush=True)
        else:
            raise ValueError('If S_tpw is not given or is None, all of kxvec, kyvec, kzvec, ' +
                             'xlim, ylim, zlim, and w must be given.')

    assert ortho == 'canon' or ortho == 'symm', \
        f'Unavailable option specified for ortho, ortho = {ortho}.'
    
    if legacy:
        S_cross_mo = -e_proj
        S_proj = S_tpw - S_cross_mo.conj().T @ S_cross_mo    # S_proj is the overlap matrix among projected TPWs.
        
        #vv These orthogonalization methods also orthonormalize the output vectors regardless
        # of the normalization of the input vectors.
        if ortho == 'canon':
            s, U = scipy.linalg.eigh(S_proj)
            X = U[:,s>=canon_thr] @ np.diag([1/np.sqrt(s0) for s0 in s[s>=canon_thr]])
        elif ortho == 'symm':
            if exact:
                print('Using exact method for X')
                s, U = scipy.linalg.eigh(S_proj)
                X = U @ np.diag([1/np.sqrt(s0) for s0 in s]) @ U.conj().T
                #^^ Exact method to calculate X. The approximate method below uses much less
                # memory but leads to worse orthogonality. The largest off-diagonal element of the
                # overlap matrix from the orthogonalized vectors can reach 1E-7, while the exact
                # method can give down to 1E-15.
            else:
                X = get_symm_X(S_proj, max_order, tol)

        n_ortho = X.shape[1]
        d_ortho = X
        e_ortho = np.einsum('ij, jk -> ik', e_proj, X, optimize=True)
    else:
        if ortho == 'canon':
            iortho = 1
        elif ortho == 'symm':
            iortho = 2
        _, n_ortho, d_ortho, e_ortho = FTPW_orthogonalize(iortho, nk, nmo, e_proj, S_tpw,
                                                          max_order, tol)

    if verb >= 1:
        print('No. of discarded projected plane waves = ', nk - n_ortho, flush=True)

    
    return d_ortho, e_ortho
#============================================================


#============================================================
def get_coupling(cf, S_cross_ao, T_mol_ao, T_cross_ao, V_mol_ao, V_cross_ao, g2e_mmmm,
                 g2e_kbbb, X, efield=None, D_mol_ao=None, D_cross_ao=None):
    '''
    efield:
      The three Cartesian components of electric field vector in a.u.
    D_mol_ao:
      Dipole matrix components in AO basis. Only used/computed if efield is given. The
      shape is (3,nao,nao).
    D_cross_ao:
      Dipole matrix components between AO and PW, <G_a|d|P_k> where d=x,y,z. Only used/
      computed if efield is given. The shape is (3,nao,npw).
    g2e_kbbb:
      2e integral objects INT2e of the type (P_k G_a|G_b G_c) (involves one PW and three
      AOs) arranged into a 1D list. c runs the fastest and k runs the slowest. k runs over
      all PWs, a and b run over all AOs, and 0<=c<=b. It can be obtained by calling get_v2e()
      with types=['kbbb']. For 1e systems, set g2e_kbbb to None.
    g2e_mmmm:
      2e integrals involving only MOs arranged into a matrix of shape (nmo*(nmo+1)/2, nmo^2)
      where nmo is the number of MOs in cf. The rows correspond to independent pairs (r,s)
      with 0<=s<=r and s runs faster than r. The columns correspond to all pairs (p,q) with p
      and q running from 0 to nmo-1. It is typically obtained by calling pyscf.ao2mo.kernel
      with intor='int2e_sph' and aosym='s2ij'. For 1e systems, set g2e_mmmm to None.
      systems.
    '''

    nao, nmo = cf.shape
    
    #==== Computation of 1e operator matrix ====#
    S_cross_mo = np.einsum('ij, ik -> jk', cf, S_cross_ao, optimize=True)
    h1e_mol_mo = np.einsum('ij, ik, kl -> jl', cf, T_mol_ao + V_mol_ao, cf, optimize=True)
    h1e_cross_mo = np.einsum('ij, ik -> jk', cf, T_cross_ao + V_cross_ao, optimize=True)

    assert (g2e_mmmm is None) == (g2e_kbbb is None), 'g2e_mmmm and g2e_kbbb must be both ' + \
        'None (1e case) or both not None (multi-e case).'
    multi_el = (g2e_mmmm is not None) and (g2e_kbbb is not None)
    if multi_el:
        g2e_mmmm = g2e_mmmm.reshape((nmo*g2e_mmmm.shape[0], nmo), order='F')
        #^^ At input, g2e_mmmm is a matrix of shape (nmo*(nmo+1)/2, nmo^2), so, we use order='F' to match
        # the index ordering of the rows of g2e_mmmm to that of g2e_mmmk. In this reordering, the first nmo
        # columns are stacked on top of each other to form the first column of the reordered matrix. The
        # remaining columns are reordered accordingly.

        
        #==== Computation of (mm|mk) matrix from (ka|aa) ====#
        #g2e_mmmk = aopw_xa.int2e_ao2mo(cf, g2e_kbbb, nao, nk)
        kbbb_sort = aopw_xa.sort_kbbb(g2e_kbbb, nao)
        nk = S_cross_ao.shape[1]
        g2e_kmmm = aopw_xa.int2e_ao2mo_kbbb(cf, [g2e_kbbb[i] for i in kbbb_sort], nk)
        last_id = aopw_xa.get_kbbb_id(nmo, nmo+nk-1, nmo-1, nmo-1, nmo-1)
        assert len(g2e_kmmm) == last_id, f'The last kkbb ID is {last_id}, whereas the length of ' + \
            f'2e integrals having kbbb type is {len(g2e_kmmm)}.'
        
    
        #==== # (mm|mk) = (mm|km)* = (km|mm)* ====#
        sorted_id = aopw_xa.sort_kbbb(g2e_kmmm, nmo)
        n3b = round(len(g2e_kbbb)/nk)
        g2e_mmmk = np.array([g2e_kmmm[i].value.conj() for i in sorted_id]).reshape((n3b,nk), order='F')
        #^^ g2e_mmmk is a matrix where the columns identify PWs and the rows identify groups
        # of three MOs. Since k is the slowest moving index in g2e_kmmm, doing reshape((n3b,nk), order='F')
        # as above rearrange g2e_kmmm into a matrix where a given column is associated to a particular k and
        # a particular row corresponds to three-MO index (q,r,s) with q and r running from 0 to nmo-1 and s
        # from 0 to r.
            
    
    #==== Calculate the 1e and 2e parts of coupling matrix ====#
    h1e_cross_kp = (h1e_cross_mo - h1e_mol_mo @ S_cross_mo) @ X
    G = h1e_cross_kp
    
    if multi_el:
        g2e_mmm_kp = (g2e_mmmk - g2e_mmmm @ S_cross_mo) @ X
        G = np.vstack((G, g2e_mmm_kp))

    if efield is not None:
        dip_mol_mo = np.einsum('d, ij, dik, kl -> jl', efield, cf, D_mol_ao, cf, optimize=True)
        dip_cross_mo = np.einsum('d, ij, dik -> jk', efield, cf, D_cross_ao, optimize=True)
        dip_cross_kp = (dip_cross_mo - dip_mol_mo @ S_cross_mo) @ X
        G = np.vstack((G, dip_cross_kp))
        
    return G        
#============================================================


#============================================================
def effective_tpw(d_ortho, e_ortho, cf, mol, sv_thr=-1, verb=0, *, S_cross_ao=None, T_cross_ao=None, 
                  V_cross_ao=None, g2e_kbbb=None, pw_k=None, xlim=None, ylim=None, zlim=None, 
                  w=None, efield=None, D_cross_ao=None):

    '''
    efield:
      The three Cartesian components of electric field vector in a.u.
    D_cross_ao:
      Only used/computed if efield is given.
    g2e_kbbb:
      2e integral objects INT2e of the type (P_k G_a|G_b G_c) (involves one PW and three
      AOs) arranged into a 1D list. c runs the fastest and k runs the slowest. k runs over
      all PWs, a and b run over all AOs, and 0<=c<=b. It can be obtained by calling get_v2e()
      with types=['kbbb'].
    '''

    T_mol_ao = mol.intor('int1e_kin_sph')
    V_mol_ao = mol.intor('int1e_nuc_sph')
    multi_el = sum(mol.nelec) >= 2
    if multi_el:
        g2e_mmmm = ao2mo.kernel(mol, cf, intor='int2e_sph', aosym='s2ij')
        #^^ g2e_mmmm is a matrix, 's2ij' means the first two indices form independent pairs,
        # nao*(nao+1)/2. The last two indices  cover all pairs, nao*nao.
        #debug print('Shape of (mm|mm) = ', g2e_mmmm.shape)
    else:
        g2e_mmmm = None
    if efield is None:
        D_mol_ao = None
    else:
        D_mol_ao = mol.intor('int1e_r_sph')
    
    if verb >= 1:
        thistime = time.time()

        
    #-------------------------------------------------------------------------
    def _check_existence(M, getfunc, code, *args, **kwargs):
        if M is None:
            if all([var is not None for var in list(args)+list(kwargs.values())]):
                M = getfunc(*args, **kwargs)
            else:
                raise ValueError(f'code {code}: Inconsistent arguments passed to {getfunc.__name__}.')
        return M
    #-------------------------------------------------------------------------
    

    S_cross_ao = _check_existence(S_cross_ao, get_ovlp_cross, 0, mol, pw_k, xlim, ylim, zlim, w)
    T_cross_ao = _check_existence(T_cross_ao, get_kin_cross, 1, mol, pw_k, xlim, ylim, zlim, w)
    V_cross_ao = _check_existence(V_cross_ao, get_vnuc_cross, 2, mol, pw_k, xlim, ylim, zlim, w)
    if efield is not None and D_cross_ao is None:
        D_cross_ao = _check_existence(D_cross_ao, get_dip_cross, 3, mol, pw_k, xlim, ylim, zlim, w)
    if verb >= 1:
        print(f'Time spent for computing 1e integrals = {time.time()-thistime:.3f}')
        thistime = time.time()
    if multi_el:
        g2e_kbbb = _check_existence(g2e_kbbb, get_v2e, 3, mol, pw_k, xlim, ylim, zlim, w, ['kbbb'])
        if isinstance(g2e_kbbb, dict):
            g2e_kbbb = g2e_kbbb['kbbb']
    else:
        g2e_kbbb = None

    if verb >= 1:
        print(f'Time spent for computing 2e integrals = {time.time()-thistime:.3f}')
        thistime = time.time()
    
    X = d_ortho
    G = get_coupling(cf, S_cross_ao, T_mol_ao, T_cross_ao, V_mol_ao, V_cross_ao, g2e_mmmm,
                     g2e_kbbb, X, efield, D_mol_ao, D_cross_ao)
    #G = np.random.rand(G.shape[0],G.shape[1])-0.5 + 1j*(np.random.rand(G.shape[0],G.shape[1])-0.5)
    #use the line above and the effective PW becomes complex.
    U, sv, Vt = scipy.linalg.svd(G, full_matrices=False)
    B = Vt[sv>sv_thr,:].conj().T
    for i in range(B.shape[1]):
        phase_factor = get_phase_ref(B[:,i])
        B[:,i] = phase_factor.conjugate() * B[:,i]
    
    return \
        sv[sv>sv_thr], \
        np.einsum('ij,jk->ik', d_ortho, B, optimize=True), \
        np.einsum('ij,jk->ik', e_ortho, B, optimize=True)
#============================================================


#============================================================
def get_effective_tpw_old(mol, cf, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, ortho, legacy=False,
                          canon_thr=1E-4, max_order=10, tol=1E-10, sv_thr=-1, efield=None, verb=0):

    '''
    Calculates the expansion coefficients of effective tPW. Good for small number of 3D k
    points.
    '''
    
    Volume = (xlim[1]-xlim[0]+2*w) * (ylim[1]-ylim[0]+2*w) * (zlim[1]-zlim[0]+2*w)
    norm = np.sqrt(Volume)
    nao = mol.nao
    pw_k = assemble_ks(kxvec, kyvec, kzvec)
    nk = len(pw_k)
    multi_el = sum(mol.nelec) >= 2
        
    
    #==== Step 1: Orthogonal projection from MO space ====#
    e_proj = projected_tpw(mol, pw_k, xlim, ylim, zlim, w, cf, verb)


    #==== Step 2: Orthogonalization of the projected vectors ====!
    S_tpw = get_ovlp_tpw(kxvec, kyvec, kzvec, xlim, ylim, zlim, w)
    d_ortho, e_ortho = orthogonalized_tpw(ortho, e_proj, canon_thr, verb, S_tpw=S_tpw,
                                          legacy=legacy, max_order=max_order, tol=tol)


    #==== Step 3: Perform SVD on the coupling matrix ====#
    if INTS_ALGO == 'xa':
        S_cross_ao = aopw_xa.ao_pw_ovlp(mol, pw_k) / norm
        pw_kin = 0.5 * np.einsum("pi,pi->p", pw_k, pw_k)
        T_cross_ao = pw_kin[None,:] * S_cross_ao
        V_cross_ao = aopw_xa.ao_pw_pot(mol, pw_k) / norm
        if multi_el:
            g2e_kbbb = aopw_xa.int_2e(mol, pw_k, set(['kbbb']), pw_norm=1/norm)
            sortid = aopw_xa.sort_kbbb(g2e_kbbb, nao)
            g2e_kbbb = [g2e_kbbb[i] for i in sortid]
        else:
            g2e_kbbb = None
        if efield is not None:
            D_cross_ao = aopw_xa.ao_pw_dipole(mol, pw_k) / norm
        else:
            D_cross_ao = None
    elif INTS_ALGO == 'xn':
        with aopw_xn.prepare(mol) as opt:
            S_cross_ao = aopw_xn.ovlp(mol, pw_k, opt=opt).T / norm
            T_cross_ao = aopw_xn.kin(mol, pw_k, opt=opt).T / norm
            V_cross_ao = aopw_xn.nuc(mol, pw_k, opt=opt).T / norm
            if multi_el:
                bkbb = aopw_xn.gpgg(mol, pw_k, opt=opt)
            if efield is not None:
                #vv aopw_xn.dipole returns (nk,3,nao) while we want (3,nao,nk).
                D_cross_ao = aopw_xn.dipole(mol, pw_k, opt=opt).transpose(1,2,0) / norm
            else:
                D_cross_ao = None

        if multi_el:
            g2e_kbbb = []
            for k in range(nk):
                for p in range(nao):
                    for q in range(nao):
                        for r in range(q+1):
                            g2e_kbbb.append(INT2e((nao+k, p, q, r), bkbb[k,p,q,r].conj()/norm))
        else:
            g2e_kbbb = None

    sv, d_eff, e_eff = effective_tpw(d_ortho, e_ortho, cf, mol, sv_thr, verb,
                                     S_cross_ao=S_cross_ao, T_cross_ao=T_cross_ao,
                                     V_cross_ao=V_cross_ao, g2e_kbbb=g2e_kbbb,
                                     efield=efield, D_cross_ao=D_cross_ao)

    return sv, d_eff, e_eff
#============================================================


#============================================================
def apply_3kron(A, B, C, v):
    nA, mA = A.shape
    nB, mB = B.shape
    nC, mC = C.shape

    # Apply C along the third dimension
    Y = C @ v.reshape((mA*mB, mC)).T  # Y.shape = (nC, mA*mB), mB > mA

    # Apply B along the second dimension
    Z = B @ Y.T.reshape((mB,nC*mA), order='F')   # Z.shape = (nB, nC*mA), mA > nC

    # Apply A along the first dimension
    W = A @ Z.T.reshape((mA,nB*nC), order='F')   # W.shape = (nA, nB*nC), nC > nB

    return W.ravel()
#============================================================


#============================================================
def apply_3kron_mat(A, B, C, v):

    mA, nA = A.shape
    mB, nB = B.shape
    mC, nC = C.shape
    _, c = v.shape

    # 1. Reshape v to (nA, nB, nC, c) and swap axis 2 and 3 -> (nA, nB, c, nC)
    #    Batched matmul with C.T of shape (nC, mC) yields (nA, nB, c, mC).
    #    Swap back -> (nA, nB, mC, c).
    tA = np.swapaxes(v.reshape(nA, nB, nC, c).swapaxes(2, 3) @ C.T, 2, 3)

    # 2. Contract mode 2: move axis 1 (nB) to end -> (nA, mC, c, nB),
    #    multiply by B.T (nB, mB) -> (nA, mC, c, mB), move axis -1 to 1 -> (nA, mB, mC, c).
    tB = np.moveaxis(np.moveaxis(tA, 1, -1) @ B.T, -1, 1)

    # 3. Contract mode 1: move axis 0 (nA) to end -> (mB, mC, c, nA),
    #    multiply by A.T (nA, mA) -> (mB, mC, c, mA), move axis -1 to 0 -> (mA, mB, mC, c).
    y = np.moveaxis(np.moveaxis(tB, 0, -1) @ A.T, -1, 0)

    return y.reshape(mA * mB * mC, c)
#============================================================


#============================================================
def apply_3kroni_mat(A, B, C, v):
    """
    Solves (C1 kron C2 kron C3) X = v given v.

    A, B, C:
      A square array or a tuple returned by scipy.linalg.cho_factor.
    v:
      The right-hand-side vector(s). Multiple RHSs can be specified by making v
      a multidimensional array.
    """

    if isinstance(A, np.ndarray) and isinstance(B, np.ndarray) and isinstance(C, np.ndarray):
        L1, low1 = cho_factor(A, lower=True)
        L2, low2 = cho_factor(B, lower=True)
        L3, low3 = cho_factor(C, lower=True)
    elif isinstance(A, tuple) and isinstance(B, tuple) and isinstance(C, tuple):
        L1, low1 = A
        L2, low2 = B
        L3, low3 = C

    
    nA = L1.shape[0]
    nB = L2.shape[0]
    nC = L3.shape[0]
    N = nA * nB * nC
    if v.shape[0] != N:
        raise ValueError(f"Expected leading dim {N}, got {v.shape[0]}")

    batch_shape = v.shape[1:]
    k = int(np.prod(batch_shape)) if batch_shape else 1
    

    # (nA, nB, nC, k) matching C-order Kronecker A (x) B (x) C
    T = v.reshape(nA, nB, nC, k)

    # Mode 1: solve A * Y = T along axis 0
    T = cho_solve((L1, low1), T.reshape(nA, -1))

    # Mode 2: solve B * Y = T along axis 1
    T = T.reshape(nA, nB, nC, k).transpose(1, 0, 2, 3).reshape(nB, -1)
    T = cho_solve((L2, low2), T)

    # Mode 3: solve C * Y = T along axis 2
    T = T.reshape(nB, nA, nC, k).transpose(2, 1, 0, 3).reshape(nC, -1)
    T = cho_solve((L3, low3), T)

    out = T.reshape(nC, nA, nB, k).transpose(1, 2, 0, 3)
    return out.reshape(v.shape)
#============================================================


#============================================================
def apply_E(vin, Sx, Sy, Sz, S_cross, norm=1.0):

    '''
    Apply E on a vector where E = S_proj_norm - I.

    Sx, Sy, Sz:
      The region-summed overlap matrices among the x, y, and z parts of the tPWs,
      respectively. They can be calculated using ovlp_tpw_1d.
    norm:
      A vector or constant containing the norm(s) of projected tPWs. By default, normalized
      projected tPWs are assumed.
    '''

    ndim = np.ndim(vin)
    if ndim == 0:
        vin = np.array([[vin]])
    elif ndim == 1:
        vin = vin[:,None]
    elif ndim == 2:
        pass
    else:
        raise ValueError('apply_E: Argument vin cannot have more than 2 dimensions.')

    #vv Do S_proj_norm vin = (1/norm S_proj 1/norm) vin
    # where S_proj = Sx \oprod Sy \oprod Sz - S_cross^\dagger S_cross
    vout = apply_3kron_mat(Sx, Sy, Sz, vin/norm[:,None])     # Calculate S_tpw vin where S_tpw is half-normalized.
    vout += - S_cross.conj().T @ (S_cross @ (vin/norm[:,None]))
    vout /= norm[:,None]       # Full-normalization

    #==== Substract I from S_proj_norm ====#
    vout -= vin

    
    if ndim == 0:
        return vout.item()
    elif ndim == 1:
        return np.ravel(vout)
    elif ndim == 2:
        return vout
#============================================================


#============================================================
def apply_symm_X(vin, c, Sx, Sy, Sz, S_cross, max_order=10, tol=1E-10):
    '''
    S_cross:
      <F_m|P_k> where F_m is an MO.
    Sx, Sy, Sz:
      The region-summed overlap matrices among the x, y, and z parts of the tPWs,
      respectively. They can be calculated using ovlp_tpw_1d.
    '''

    Sx_diag = np.diag(Sx)
    Sy_diag = np.diag(Sy)
    Sz_diag = np.diag(Sz)

    #==== Norm of the projected PWs ====#
    norm = np.kron(np.kron(Sx_diag, Sy_diag), Sz_diag) - \
        np.einsum('ij,ij->j', S_cross.conj(), S_cross)
    norm = np.sqrt(norm.real)
    print('check norm (min max) = ', np.min(norm), np.max(norm))

    icode = 1
    vout = c[0] * vin
    win = vin.copy()
    for i in range(1, max_order+1):
        wout = apply_E(win, Sx, Sy, Sz, S_cross, norm=norm)
        correction = c[i] * wout
        vout += correction
        cnorm = np.linalg.norm(correction)
        if cnorm < tol:
            icode = 0
            break
        win = wout.copy()
            
    return vout, cnorm, icode
#============================================================


#============================================================
def apply_symm_XH(vin, c, Sx, Sy, Sz, S_cross, max_order=10, tol=1E-10):
    '''
    For symmetric orthogonalization, X is Hermitian.
    '''
    
    return apply_symm_X(vin, c, Sx, Sy, Sz, S_cross, max_order, tol)
#============================================================


#============================================================
def get_effective_tpw_mv(mol, nsv, cf, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, max_order=15, 
                         tol=1E-10, solver='propack', efield=None, verb=0):
    '''
    Calculates the expansion coefficients of effective tPW. Good for small and large number
    of 3D k points.
    '''

    #--------------------------------------------------------
    def _apply_G(vin, Sx, Sy, Sz, S_cross, h1e_mol, h1e_cross, g2e_mmmm, g2e_mmmk, c, 
                 D_mol=None, D_cross=None, max_order=10, tol=1E-10):
        '''
        Sx, Sy, Sz:
          The region-summed overlap matrices among the x, y, and z parts of the tPWs,
          respectively. They can be calculated using ovlp_tpw_1d.
        g2e_mmmk:
          2e integral the type (M_a M_b|M_c P_k). For 1e systems, set g2e_mmmk to None.
        g2e_mmmm:
          2e integral the type (M_a M_b|M_c M_d). For 1e systems, set g2e_mmmm to None.
        '''

        assert len(vin) == h1e_cross.shape[1], \
            f'The length of input vector, {len(vin)}, to _apply_G must be equal to ' + \
            f'{h1e_cross.shape[1]}.'
        assert (D_mol is None) == (D_cross is None), \
            '_apply_G: If either D_mol or D_cross is provided, the other one must be provided too.'
        
        Xv, cnorm, icode = apply_symm_X(vin.ravel(), c, Sx, Sy, Sz, S_cross, max_order, tol)
        assert icode == 0, \
            'The application of X on vin is not converged, try decreasing tol or ' + \
            f'increasing max_order. Correction norm = {cnorm:.6e}'
        SXv = S_cross @ Xv

        #==== 1e part ====#
        vout_1e_1 = h1e_cross @ Xv
        vout_1e_2 = h1e_mol @ SXv
        vout = (vout_1e_1-vout_1e_2).ravel()

        #==== 2e part ====#
        assert (g2e_mmmm is None) == (g2e_kbbb is None), 'g2e_mmmm and g2e_mmmk must be both ' + \
            'None (1e case) or both not None (multi-e case).'
        multi_el = (g2e_mmmm is not None) and (g2e_mmmk is not None)
        if multi_el:
            vout_2e_1 = g2e_mmmk @ Xv
            vout_2e_2 = g2e_mmmm @ SXv
            vout = np.hstack((vout, (vout_2e_1-vout_2e_2).ravel()))

        #==== Output with dipole ====#
        if D_mol is not None and D_cross is not None:
            vout_dip_1 = D_cross @ Xv
            vout_dip_2 = D_mol @ SXv
            vout = np.hstack( (vout, (vout_dip_1-vout_dip_2).ravel()) )

        return vout
    #--------------------------------------------------------

    #--------------------------------------------------------
    def _apply_GH(vin, Sx, Sy, Sz, S_cross, h1e_mol, h1e_cross, g2e_mmmm, g2e_mmmk, c, 
                  D_mol=None, D_cross=None, max_order=10, tol=1E-10):
        '''
        Sx, Sy, Sz:
          The region-summed overlap matrices among the x, y, and z parts of the tPWs,
          respectively. They can be calculated using ovlp_tpw_1d.
        g2e_mmmk:
          2e integral the type (M_a M_b|M_c P_k). For 1e systems, set g2e_mmmk to None.
        g2e_mmmm:
          2e integral the type (M_a M_b|M_c M_d). For 1e systems, set g2e_mmmm to None.
        '''

        nmo = h1e_cross.shape[0]
        assert (D_mol is None) == (D_cross is None), \
            '_apply_GH: If either D_mol or D_cross is provided, the other one must be provided too.'
        using_dipole = D_mol is not None and D_cross is not None
        if using_dipole:
            ndip = nmo
        else:
            ndip = 0

        assert (g2e_mmmm is None) == (g2e_kbbb is None), 'g2e_mmmm and g2e_kbbb must be both ' + \
            'None (1e case) or both not None (multi-e case).'
        multi_el = (g2e_mmmm is not None) and (g2e_kbbb is not None)
        if multi_el:
            n3b = g2e_mmmk.shape[0]
        else:
            n3b = 0
            
        assert len(vin) == nmo + n3b + ndip, \
            f'The length of input vector, {len(vin)}, to _apply_GH must be equal to ' + \
            f'{nmo}+{n3b}+{ndip} = {nmo+n3b+ndip}.'

        
        #==== 1e part ====#
        h1e_vin = h1e_cross.conj().T @ vin[:nmo]
        vout_1e_1, cnorm, icode = apply_symm_XH(h1e_vin.ravel(), c, Sx, Sy, Sz, S_cross, max_order, tol)
        assert icode == 0, \
            'Code 0. The application of X^H on vin is not converged, try decreasing tol or ' + \
            f'increasing max_order. Correction norm = {cnorm:.6e}'
        
        S_h1e_vin = S_cross.conj().T @ (h1e_mol.conj().T @ vin[:nmo])
        vout_1e_2, cnorm, icode = apply_symm_XH(S_h1e_vin.ravel(), c, Sx, Sy, Sz, S_cross, max_order, tol)
        assert icode == 0, \
            'Code 1. The application of X^H on vin is not converged, try decreasing tol or ' + \
            f'increasing max_order. Correction norm = {cnorm:.6e}'

        vout = (vout_1e_1-vout_1e_2).ravel()


        #==== 2e part ====#
        if multi_el:
            g2e_vin = g2e_mmmk.conj().T @ vin[nmo:nmo+n3b]
            vout_2e_1, cnorm, icode = apply_symm_XH(g2e_vin.ravel(), c, Sx, Sy, Sz, S_cross, max_order, tol)
            assert icode == 0, \
                'Code 2. The application of X^H on vin is not converged, try decreasing tol or ' + \
                f'increasing max_order. Correction norm = {cnorm:.6e}'
            
            S_g2e_vin = S_cross.conj().T @ (g2e_mmmm.conj().T @ vin[nmo:nmo+n3b])
            vout_2e_2, cnorm, icode = apply_symm_XH(S_g2e_vin.ravel(), c, Sx, Sy, Sz, S_cross, max_order, tol)
            assert icode == 0, \
                'Code 3. The application of X^H on vin is not converged, try decreasing tol or ' + \
                f'increasing max_order. Correction norm = {cnorm:.6e}'
            
            vout += (vout_2e_1-vout_2e_2).ravel()

        
        #==== Dipole part ====#
        if using_dipole:
            D_vin = D_cross.conj().T @ vin[nmo+n3b:]
            vout_dip_1, cnorm, icode = apply_symm_XH(D_vin.ravel(), c, Sx, Sy, Sz,
                                                      S_cross, max_order, tol)
            assert icode == 0, \
                'Code 4. The application of X^H on vin is not converged, try decreasing ' + \
                f'tol or increasing max_order. Correction norm = {cnorm:.6e}'
            
            S_D_vin = S_cross.conj().T @ (D_mol.conj().T @ vin[nmo+n3b:])
            vout_dip_2, cnorm, icode = apply_symm_XH(S_D_vin.ravel(), c, Sx, Sy, Sz,
                                                      S_cross, max_order, tol)
            assert icode == 0, \
                'Code 5. The application of X^H on vin is not converged, try decreasing ' + \
                f'tol or increasing max_order. Correction norm = {cnorm:.6e}'

            #==== Output with dipole ====#
            vout += (vout_dip_1-vout_dip_2).ravel()

        return vout
    #--------------------------------------------------------

    #--------------------------------------------------------
    def check_adjoint(apply_A, apply_AH, m, n, trials=5, tol=1e-10):
        rng = np.random.default_rng(1234)
        errors = []
    
        for _ in range(trials):
            x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
            y = rng.standard_normal(m) + 1j * rng.standard_normal(m)
    
            Ax = apply_A(x)
            AHy = apply_AH(y)
    
            lhs = np.vdot(Ax, y)
            rhs = np.vdot(x, AHy)
    
            scale = max(
                np.linalg.norm(Ax) * np.linalg.norm(y),
                np.linalg.norm(x) * np.linalg.norm(AHy),
                np.finfo(float).tiny
            )
            errors.append(abs(lhs - rhs) / scale)
    
        max_error = max(errors)
        print(f"Maximum relative adjoint error: {max_error:.3e}", flush=True)
        print("Adjoint test:", "PASSED" if max_error < tol else "FAILED", flush=True)
    
        return max_error
    #--------------------------------------------------------

    
    
    Volume = (xlim[1]-xlim[0]+2*w) * (ylim[1]-ylim[0]+2*w) * (zlim[1]-zlim[0]+2*w)
    norm = np.sqrt(Volume)
    nao, nmo = cf.shape
    if efield is not None:
        ndip = nmo
    else:
        ndip = 0
    pw_k = assemble_ks(kxvec, kyvec, kzvec)
    nk = len(pw_k)
    assert nsv <= nk, \
        'The number of requested effective PWs cannot exceed the number of underlying tPWs.' 
    

    #print('here0', flush=True)


    #==== Calculate AO-AO 1e matrices ====#
    T_mol_ao = mol.intor('int1e_kin_sph')
    V_mol_ao = mol.intor('int1e_nuc_sph')
    h1e_mol = cf.T @ (T_mol_ao + V_mol_ao) @ cf
    if efield is not None:
        D_mol_ao = np.einsum('d, dij -> ij', efield, mol.intor('int1e_r_sph'))
        D_mol = cf.T @ D_mol_ao @ cf
    else:
        D_mol = None


    #print('here1', flush=True)
        
    #==== Calculate MO-MO (mm|mm) matrix ====#
    multi_el = sum(mol.nelec) >= 2
    if multi_el:
        g2e_mmmm = ao2mo.kernel(mol, cf, intor='int2e_sph', aosym='s2ij')
        #^^ g2e_mmmm is a matrix, 's2ij' means the first two indices form independent pairs,
        # nao*(nao+1)/2. The last two indices  cover all pairs, nao*nao.
        g2e_mmmm = g2e_mmmm.reshape((nmo*g2e_mmmm.shape[0], nmo), order='F')
        #^^ At input, g2e_mmmm is a matrix of shape (nmo*(nmo+1)/2, nmo^2), so, we use order='F' to match
        # the index ordering of the rows of g2e_mmmm to that of g2e_mmmk. In this reordering, the first nmo
        # columns are stacked on top of each other to form the first column of the reordered matrix. The
        # remaining columns are reordered accordingly.
    else:
        g2e_mmmm = None

    #print('here2', flush=True)

    #==== Calculate AO-PW 1e and 2e matrices ====#
    if INTS_ALGO == 'xa':
        S_cross_ao = aopw_xa.ao_pw_ovlp(mol, pw_k) / norm
        pw_kin = 0.5 * np.einsum("pi,pi->p", pw_k, pw_k)
        T_cross_ao = pw_kin[None,:] * S_cross_ao
        V_cross_ao = aopw_xa.ao_pw_pot(mol, pw_k) / norm
        if multi_el:
            g2e_kbbb = aopw_xa.int_2e(mol, pw_k, set(['kbbb']), pw_norm=1/norm)
            sortid = aopw_xa.sort_kbbb(g2e_kbbb, nao)
            g2e_kbbb = [g2e_kbbb[i] for i in sortid]
        else:
            g2e_kbbb = None
        if efield is not None:
            D_cross_ao = np.einsum('d, dij -> ij', efield,
                                   aopw_xa.ao_pw_dipole(mol, pw_k) / norm,
                                   optimize=True)
    elif INTS_ALGO == 'xn':
        with aopw_xn.prepare(mol) as opt:
            S_cross_ao = aopw_xn.ovlp(mol, pw_k, opt=opt).T / norm
            T_cross_ao = aopw_xn.kin(mol, pw_k, opt=opt).T / norm
            V_cross_ao = aopw_xn.nuc(mol, pw_k, opt=opt).T / norm
            if multi_el:
                bkbb = aopw_xn.gpgg(mol, pw_k, opt=opt)
            if efield is not None:
                #vv aopw_xn.dipole returns (nk,3,nao) while we want (3,nao,nk).
                D_cross_ao = np.einsum('d, dij -> ij', efield,
                                       aopw_xn.dipole(mol, pw_k, opt=opt).transpose(1,2,0) / norm,
                                       optimize=True)

        if multi_el:
            g2e_kbbb = []
            for k in range(nk):
                for p in range(nao):
                    for q in range(nao):
                        for r in range(q+1):
                            g2e_kbbb.append(INT2e((nao+k, p, q, r), bkbb[k,p,q,r].conj()/norm))
        else:
            g2e_kbbb = None


    #print('here3', flush=True)

    #==== Calculate MO-PW 1e matrices ====#
    S_cross = cf.T @ S_cross_ao
    h1e_cross = cf.T @ (T_cross_ao + V_cross_ao)
    if efield is not None:
        D_cross = cf.T @ D_cross_ao
    else:
        D_cross = None


    #==== Calculate MO-PW 2e (mm|mk) matrices from (ka|aa) ====#
    if multi_el:
        sortid_2e = aopw_xa.sort_kbbb(g2e_kbbb, nao)
        g2e_kmmm = aopw_xa.int2e_ao2mo_kbbb(cf, [g2e_kbbb[i] for i in sortid_2e], nk)
        sortid_2e = aopw_xa.sort_kbbb(g2e_kmmm, nmo)
        n3b = round(len(g2e_kbbb)/nk)
        g2e_mmmk = np.array([g2e_kmmm[i].value.conj() for i in sortid_2e]).reshape((n3b,nk), order='F')
        #^^ (mm|mk) = (mm|km)* = (km|mm)*
        #^^ g2e_mmmk is a matrix where the columns identify PWs and the rows identify groups
        # of three MOs. Since k is the slowest moving index in g2e_kmmm, doing reshape((n3b,nk), order='F')
        # as above rearrange g2e_kmmm into a matrix where a given column is associated to a particular k and
        # a particular row corresponds to three-MO index (q,r,s) with q and r running from 0 to nmo-1 and s
        # from 0 to r.
    else:
        n3b = 0
        g2e_mmmk = None

    #print('nmo, n3b, nk', nmo, n3b, nk, flush=True)


    #==== Define G and G^H linear operators ====#
    cc = get_binom(max_order)
    Sx = np.sum( ovlp_tpw_1d(kxvec, xlim[0], xlim[1], w), axis=0 )
    Sy = np.sum( ovlp_tpw_1d(kyvec, ylim[0], ylim[1], w), axis=0 )
    Sz = np.sum( ovlp_tpw_1d(kzvec, zlim[0], zlim[1], w), axis=0 )
    apply_G = partial(_apply_G,
                      Sx=Sx, Sy=Sy, Sz=Sz, S_cross=S_cross, h1e_mol=h1e_mol, 
                      h1e_cross=h1e_cross, g2e_mmmm=g2e_mmmm, g2e_mmmk=g2e_mmmk, c=cc,
                      D_mol=D_mol, D_cross=D_cross, max_order=max_order, tol=tol)
    apply_GH = partial(_apply_GH,
                       Sx=Sx, Sy=Sy, Sz=Sz, S_cross=S_cross, h1e_mol=h1e_mol, 
                       h1e_cross=h1e_cross, g2e_mmmm=g2e_mmmm, g2e_mmmk=g2e_mmmk, c=cc,
                       D_mol=D_mol, D_cross=D_cross, max_order=max_order, tol=tol)

    
    #print('here6', flush=True)

    
    #==== Ensure adjointness between G and G^H ====#
    adjoint_err = check_adjoint(apply_G, apply_GH, m=nmo+n3b+ndip, n=nk)

    
    #==== Solve the iterative SVD ====#
    Aop = LinearOperator(shape=(nmo+n3b+ndip, nk), matvec=apply_G, rmatvec=apply_GH, dtype=complex)
    _, sv, Vh = svds(Aop, k=nsv, which="LM", solver=solver, return_singular_vectors="vh",
                     tol=1e-8)
    
    #==== Construct the transformation matrix ====#
    idx = np.argsort(sv)[::-1]
    sv = sv[idx]
    B = Vh[idx, :].conj().T
    for i in range(len(sv)):
        phase_factor = get_phase_ref(B[:,i])
        B[:,i] = phase_factor.conjugate() * B[:,i]


    #==== Calculate the coefficients ====#
    d_eff = np.zeros((nk,len(sv)), dtype=complex)
    for i in range(len(sv)):
        d_eff[:,i], cnorm, icode = apply_symm_X(B[:,i], cc, Sx, Sy, Sz, S_cross, max_order, tol)
        assert icode == 0, \
            f'Code B-{i}. The application of X^H on vin is not converged, try decreasing tol or ' + \
            f'increasing max_order. Correction norm = {cnorm:.6e}'
    e_eff = - S_cross @ d_eff
    
    return sv, d_eff, e_eff
#============================================================


#============================================================
def get_effective_tpw(mol, cf, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, max_order=15, 
                      tol=1E-10, sv_thr=-1, efield=None, verb=0):

    '''
    Applies X on columns of input vin at once, while get_effective_tpw_mv applies on one column
    at a time.
    '''
    
    Volume = (xlim[1]-xlim[0]+2*w) * (ylim[1]-ylim[0]+2*w) * (zlim[1]-zlim[0]+2*w)
    norm = np.sqrt(Volume)
    nao, nmo = cf.shape
    pw_k = assemble_ks(kxvec, kyvec, kzvec)
    nk = len(pw_k)


    #==== Calculate <MO|h_1e|MO> matrices ====#
    T_mol_ao = mol.intor('int1e_kin_sph')
    V_mol_ao = mol.intor('int1e_nuc_sph')
    h1e_mol = cf.T @ (T_mol_ao + V_mol_ao) @ cf

    
    #==== Calculate <MO|D_i|MO> ====#
    if efield is not None:
        D_mol_ao = np.einsum('d, dij -> ij', efield, mol.intor('int1e_r_sph'))
        D_mol = cf.T @ D_mol_ao @ cf
    else:
        D_mol = None

        
    #==== Calculate (MO MO|MO MO) ====#
    multi_el = sum(mol.nelec) >= 2
    if multi_el:
        g2e_mmmm = ao2mo.kernel(mol, cf, intor='int2e_sph', aosym='s2ij')
        #^^ g2e_mmmm is a matrix, 's2ij' means the first two indices form independent pairs,
        # nao*(nao+1)/2. The last two indices  cover all pairs, nao*nao.
        g2e_mmmm = g2e_mmmm.reshape((nmo*g2e_mmmm.shape[0], nmo), order='F')
        #^^ At input, g2e_mmmm is a matrix of shape (nmo*(nmo+1)/2, nmo^2), so, we use order='F' to match
        # the index ordering of the rows of g2e_mmmm to that of g2e_mmmk. In this reordering, the first nmo
        # columns are stacked on top of each other to form the first column of the reordered matrix. The
        # remaining columns are reordered accordingly.
    else:
        g2e_mmmm = None


    #==== Calculate <AO|tPW>, <AO|h_1e|tPW>, <AO|D_i|tPW>, and (tPW AO|AO AO) ====#
    if INTS_ALGO == 'xa':
        S_cross_ao = aopw_xa.ao_pw_ovlp(mol, pw_k) / norm
        pw_kin = 0.5 * np.einsum("pi,pi->p", pw_k, pw_k)
        T_cross_ao = pw_kin[None,:] * S_cross_ao
        V_cross_ao = aopw_xa.ao_pw_pot(mol, pw_k) / norm
        if multi_el:
            g2e_kbbb = aopw_xa.int_2e(mol, pw_k, set(['kbbb']), pw_norm=1/norm)
            sortid = aopw_xa.sort_kbbb(g2e_kbbb, nao)
            g2e_kbbb = [g2e_kbbb[i] for i in sortid]
        else:
            g2e_kbbb = None
        if efield is not None:
            D_cross_ao = np.einsum('d, dij -> ij', efield,
                                   aopw_xa.ao_pw_dipole(mol, pw_k) / norm,
                                   optimize=True)
    elif INTS_ALGO == 'xn':
        with aopw_xn.prepare(mol) as opt:
            S_cross_ao = aopw_xn.ovlp(mol, pw_k, opt=opt).T / norm
            T_cross_ao = aopw_xn.kin(mol, pw_k, opt=opt).T / norm
            V_cross_ao = aopw_xn.nuc(mol, pw_k, opt=opt).T / norm
            if multi_el:
                bkbb = aopw_xn.gpgg(mol, pw_k, opt=opt)
            if efield is not None:
                #vv aopw_xn.dipole returns (nk,3,nao) while we want (3,nao,nk).
                D_cross_ao = np.einsum('d, dij -> ij', efield,
                                       aopw_xn.dipole(mol, pw_k, opt=opt).transpose(1,2,0) / norm,
                                       optimize=True)

        if multi_el:
            g2e_kbbb = []
            for k in range(nk):
                for p in range(nao):
                    for q in range(nao):
                        for r in range(q+1):
                            g2e_kbbb.append(INT2e((nao+k, p, q, r), bkbb[k,p,q,r].conj()/norm))
        else:
            g2e_kbbb = None


    #==== Calculate <MO|tPW>, <MO|h_1e|tPW>, <MO|D_i|tPW>, and (MO MO|MO tPW) ====#
    S_cross = cf.T @ S_cross_ao
    h1e_cross = cf.T @ (T_cross_ao + V_cross_ao)
    if efield is not None:
        D_cross = cf.T @ D_cross_ao
    else:
        D_cross = None
    if multi_el:
        sortid_2e = aopw_xa.sort_kbbb(g2e_kbbb, nao)
        g2e_kmmm = aopw_xa.int2e_ao2mo_kbbb(cf, [g2e_kbbb[i] for i in sortid_2e], nk)
        sortid_2e = aopw_xa.sort_kbbb(g2e_kmmm, nmo)
        n3b = round(len(g2e_kbbb)/nk)
        g2e_mmmk = np.array([g2e_kmmm[i].value.conj() for i in sortid_2e]).reshape((n3b,nk), order='F')
        #^^ (mm|mk) = (mm|km)* = (km|mm)*
        #^^ g2e_mmmk is a matrix where the columns identify PWs and the rows identify groups
        # of three MOs. Since k is the slowest moving index in g2e_kmmm, doing reshape((n3b,nk), order='F')
        # as above rearrange g2e_kmmm into a matrix where a given column is associated to a particular k and
        # a particular row corresponds to three-MO index (q,r,s) with q and r running from 0 to nmo-1 and s
        # from 0 to r.
    else:
        n3b = 0
        g2e_mmmk = None

        
    #==== Calculate the 1e and 2e parts of coupling matrix ====#
    cc = get_binom(max_order)
    Sx = np.sum( ovlp_tpw_1d(kxvec, xlim[0], xlim[1], w), axis=0 )
    Sy = np.sum( ovlp_tpw_1d(kyvec, ylim[0], ylim[1], w), axis=0 )
    Sz = np.sum( ovlp_tpw_1d(kzvec, zlim[0], zlim[1], w), axis=0 )


    #==== Build the coupling matrix ====#
    vin = (h1e_cross - h1e_mol @ S_cross).conj().T
    if multi_el:
        vin_ = (g2e_mmmk - g2e_mmmm @ S_cross).conj().T
        vin = np.hstack((vin, vin_))
    if efield is not None:
        vin_ = (D_cross - D_mol @ S_cross).conj().T
        vin = np.hstack((vin, vin_))
        
    vout, cnorm, icode = apply_symm_XH(vin, cc, Sx, Sy, Sz, S_cross, max_order=max_order, tol=tol)
    assert icode == 0, \
        'a1. The application of X^H on vin is not converged, try decreasing tol or ' + \
         f'increasing max_order. Correction norm = {cnorm:.6e}'
    #import tPW.tools.tools as tpwtools
    #Sprojv = partial(tpwtools.apply_Sproj,
    #                  Sx=Sx, Sy=Sy, Sz=Sz, S_cross=S_cross)
    #vout = tpwtools.apply_symm_X_v2(Sprojv, vin, 12)


    #==== SVD ====#
    U, sv, Vt = scipy.linalg.svd(vout.conj().T, full_matrices=False)
    print('G error = ', np.max(np.abs(U @ np.diag(sv) @ Vt - vout.conj().T)), flush=True)


    #==== Calculate the MO and tPW coefficients of ePW ====#
    B = Vt[sv>sv_thr,:].conj().T
    for i in range(B.shape[1]):
        phase_factor = get_phase_ref(B[:,i])
        B[:,i] = phase_factor.conjugate() * B[:,i]

        
    Icheck = B.conj().T @ B
    ds = np.trace(Icheck)
    mask = ~np.eye(Icheck.shape[0], dtype=bool)
    ods = np.max(np.abs(Icheck)[mask])
    print('B ds, ods = ', ds, ods)
    


    d_eff, cnorm, icode = apply_symm_X(B, cc, Sx, Sy, Sz, S_cross, max_order, tol)
    assert icode == 0, \
        f'Code B1. The application of X^H on vin is not converged, try decreasing tol or ' + \
        f'increasing max_order. Correction norm = {cnorm:.6e}'
    #d_eff = tools.apply_symm_X_v2(Sprojv, B, 12)
    e_eff = - S_cross @ d_eff
    
    return sv, d_eff, e_eff
#============================================================


#============================================================
def get_effective_tpw_dip(mol, cf, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, efield, max_order=15,
                          tol=1E-10, sv_thr=-1, verb=0):

    print('Using dipole coupling matrix', flush=True)
    Volume = (xlim[1]-xlim[0]+2*w) * (ylim[1]-ylim[0]+2*w) * (zlim[1]-zlim[0]+2*w)
    norm = np.sqrt(Volume)
    nao, nmo = cf.shape
    pw_k = assemble_ks(kxvec, kyvec, kzvec)


    
    #==== Calculate <MO|D_i|MO> ====#
    D_mol_ao = np.einsum('d, dij -> ij', efield, mol.intor('int1e_r_sph'))
    D_mol = cf.T @ D_mol_ao @ cf


    #==== Calculate <AO|tPW>, <AO|h_1e|tPW>, <AO|D_i|tPW>, and (tPW AO|AO AO) ====#
    if INTS_ALGO == 'xa':
        S_cross_ao = aopw_xa.ao_pw_ovlp(mol, pw_k) / norm
        D_cross_ao = np.einsum('d, dij -> ij', efield,
                                   aopw_xa.ao_pw_dipole(mol, pw_k) / norm,
                                   optimize=True)
    elif INTS_ALGO == 'xn':
        with aopw_xn.prepare(mol) as opt:
            S_cross_ao = aopw_xn.ovlp(mol, pw_k, opt=opt).T / norm
            D_cross_ao = np.einsum('d, dij -> ij', efield,
                                   aopw_xn.dipole(mol, pw_k, opt=opt).transpose(1,2,0) / norm,
                                   optimize=True)


    #==== Calculate <MO|tPW>, <MO|h_1e|tPW>, <MO|D_i|tPW>, and (MO MO|MO tPW) ====#
    S_cross = cf.T @ S_cross_ao
    D_cross = cf.T @ D_cross_ao

        
    #==== Calculate the 1e and 2e parts of coupling matrix ====#
    cc = get_binom(max_order)
    Sx = np.sum( ovlp_tpw_1d(kxvec, xlim[0], xlim[1], w), axis=0 )
    Sy = np.sum( ovlp_tpw_1d(kyvec, ylim[0], ylim[1], w), axis=0 )
    Sz = np.sum( ovlp_tpw_1d(kzvec, zlim[0], zlim[1], w), axis=0 )


    #==== Build the coupling matrix ====#
    vin = (D_cross - D_mol @ S_cross).conj().T

        
    vout, cnorm, icode = apply_symm_XH(vin, cc, Sx, Sy, Sz, S_cross, max_order=max_order, tol=tol)
    assert icode == 0, \
        'a1. The application of X^H on vin is not converged, try decreasing tol or ' + \
         f'increasing max_order. Correction norm = {cnorm:.6e}'
    #import tPW.tools.tools as tpwtools
    #Sprojv = partial(tpwtools.apply_Sproj,
    #                  Sx=Sx, Sy=Sy, Sz=Sz, S_cross=S_cross)
    #vout = tpwtools.apply_symm_X_v2(Sprojv, vin, 12)


    #==== SVD ====#
    U, sv, Vt = scipy.linalg.svd(vout.conj().T, full_matrices=False)
    print('G error = ', np.max(np.abs(U @ np.diag(sv) @ Vt - vout.conj().T)), flush=True)


    #==== Calculate the MO and tPW coefficients of ePW ====#
    B = Vt[sv>sv_thr,:].conj().T
    for i in range(B.shape[1]):
        phase_factor = get_phase_ref(B[:,i])
        B[:,i] = phase_factor.conjugate() * B[:,i]

        
    Icheck = B.conj().T @ B
    ds = np.trace(Icheck)
    mask = ~np.eye(Icheck.shape[0], dtype=bool)
    ods = np.max(np.abs(Icheck)[mask])
    print('B ds, ods = ', ds, ods)
    


    d_eff, cnorm, icode = apply_symm_X(B, cc, Sx, Sy, Sz, S_cross, max_order, tol)
    assert icode == 0, \
        f'Code B1. The application of X^H on vin is not converged, try decreasing tol or ' + \
        f'increasing max_order. Correction norm = {cnorm:.6e}'
    #d_eff = tools.apply_symm_X_v2(Sprojv, B, 12)
    e_eff = - S_cross @ d_eff
    
    return sv, d_eff, e_eff
#============================================================


#============================================================
def get_op_blocks(labels, mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, cf_mo=None, nu0=6,
                  rtol=1e-13, atol=1e-13, rtol0=1e-10, atol0=1e-10):

    use_mo = cf_mo is not None
    labels0 = labels.lower()
    
    Volume = (xlim[1]-xlim[0]+2*w) * (ylim[1]-ylim[0]+2*w) * (zlim[1]-zlim[0]+2*w)
    norm = np.sqrt(Volume)
    nao, nmo = cf_mo.shape
    pw_k = assemble_ks(kxvec, kyvec, kzvec)

    #==== Calculates <AO|O|tPW> for various operators O ====#
    if INTS_ALGO == 'xa':
        if 's' in labels0 or 't' in labels0 or 'p' in labels0:
            Scross_ao = aopw_xa.ao_pw_ovlp(mol, pw_k) / norm
        if 'v' in labels0:
            Vcross_ao = aopw_xa.ao_pw_pot(mol, pw_k) / norm
        if 'd' in labels0:
            Dcross_ao = aopw_xa.ao_pw_dipole(mol, pw_k) / norm
    elif INTS_ALGO == 'xn':
        with aopw_xn.prepare(mol) as opt:
            if 's' in labels0 or 't' in labels0 or 'p' in labels0:
                Scross_ao = aopw_xn.ovlp(mol, pw_k, opt=opt).T / norm
            if 'v' in labels0:
                Vcross_ao = aopw_xn.nuc(mol, pw_k, opt=opt).T / norm
            if 'd' in labels0:
                #vv aopw_xn.dipole returns (nk,3,nao) while we want (3,nao,nk).
                Dcross_ao = aopw_xn.dipole(mol, pw_k, opt=opt).transpose(1,2,0) / norm

    #==== Calculates <AO|T_i|tPW> for i=x,y,z ====#
    if 't' in labels0:
        Tcross_ao = np.array( [np.outer(np.ones(nao), pw_k[:,i]**2/2) * Scross_ao for i in range(3)] )
    if 'p' in labels0:
        Pcross_ao = np.array( [np.outer(np.ones(nao), pw_k[:,i]) * Scross_ao for i in range(3)] )

                
    Sx = ovlp_tpw_1d(kxvec, xlim[0], xlim[1], w)
    Sx_ = np.sum(Sx, axis=0)
    Sy = ovlp_tpw_1d(kyvec, ylim[0], ylim[1], w)
    Sy_ = np.sum(Sy, axis=0)
    Sz = ovlp_tpw_1d(kzvec, zlim[0], zlim[1], w)
    Sz_ = np.sum(Sz, axis=0)

    
    #------------------------------------------------------------------------
    def _get_ovlp_blocks():
        #==== Calculates <AO|AO> ====#
        Smol_ao = mol.intor('int1e_ovlp_sph')

        #==== Calculates <tPW_i|tPW_i> for i=x,y,z ====#
        Stpw = (Sx_, Sy_, Sz_)

        if use_mo:        
            #==== Transforms to <MO|MO> and <MO|tPW> ====#
            Smol = cf_mo.T @ Smol_ao @ cf_mo
            Scross = cf_mo.T @ Scross_ao
            return Smol, Scross, Stpw
        else:
            return Smol_ao, Scross_ao, Stpw
    #------------------------------------------------------------------------
    
    #------------------------------------------------------------------------
    def _get_kin_blocks():
        #==== Calculates <AO|T|AO> ====#
        Tmol_ao = - np.array( [mol.intor('int1e_ipipovlp', comp=9).reshape(3, 3, nao, nao)[i,i,:,:]
                            for i in range(3)] ) / 2

        #==== Calculates <tPW_i|T_i|tPW_i> for i=x,y,z ====#
        Tx_tpw = kin_tpw_1d(kxvec, w, Sreg=Sx)
        Ty_tpw = kin_tpw_1d(kyvec, w, Sreg=Sy)
        Tz_tpw = kin_tpw_1d(kzvec, w, Sreg=Sz)
        Ttpw = ((Tx_tpw, Sy_, Sz_),
                (Sx_, Ty_tpw, Sz_),
                (Sx_, Sy_, Tz_tpw))

        if use_mo:
            #==== Transforms to <MO|T|MO> and <MO|T|tPW> ====#
            Tmol = np.zeros((3,nmo,nmo))
            Tcross = np.zeros((3,nmo,Tcross_ao.shape[2]), dtype=complex)
            for i in range(3):
                Tmol[i,:,:] = cf_mo.T @ Tmol_ao[i,:,:] @ cf_mo
                Tcross[i,:,:] = cf_mo.T @ Tcross_ao[i,:,:]
            return Tmol, Tcross, Ttpw
        else:
            return Tmol_ao, Tcross_ao, Ttpw
    #------------------------------------------------------------------------

    #------------------------------------------------------------------------
    def _get_vnuc_blocks():
        #==== Calculates <AO|V|AO> ====#
        Vmol_ao = mol.intor('int1e_nuc_sph')

        #==== Calculates <tPW|V|tPW> ====#
        nks = (len(kxvec), len(kyvec), len(kzvec))
        qint = (kxvec[1]-kxvec[0],
                kyvec[1]-kyvec[0],
                kzvec[1]-kzvec[0])
        nM = (2*nks[0], 2*nks[1], 2*nks[2])
        Zn = mol.atom_charge(0)
        ctr = mol.atom_coord(0)
        Vcirc = pwcb.calc_vnuc_circulant_ts_bc(Zn, ctr, nks, qint, nM, w, xlim, ylim, zlim, nfactor=Volume, 
                                            nu0=nu0, rtol=rtol, atol=atol, rtol0=rtol0, atol0=atol0)
        #Vcirc = pwcb.calc_vnuc_circulant_ts(Zn, ctr, nks, qint, nM, w, xlim, ylim, zlim, nfactor=Volume, 
        #                                    nu0=nu0, rtol=rtol, atol=atol, rtol0=rtol0, atol0=atol0)

        if use_mo:
            #==== Transforms to <MO|V|MO> and <MO|V|tPW> ====# 
            Vmol = cf_mo.T @ Vmol_ao @ cf_mo
            Vcross = cf_mo.T @ Vcross_ao
            return Vmol, Vcross, Vcirc
        else:
            return Vmol_ao, Vcross_ao, Vcirc
    #------------------------------------------------------------------------

    #------------------------------------------------------------------------
    def _get_dip_blocks():
        #==== Calculates <AO|D|AO> ====#
        Dmol_ao = mol.intor('int1e_r_sph', comp=3)

        #==== Calculates <tPW_i|D_i|tPW_i> for i=x,y,z ====#
        Dx_tpw = dip_tpw_1d(kxvec, xlim[0], xlim[1], w, Sreg=Sx)
        Dy_tpw = dip_tpw_1d(kyvec, ylim[0], ylim[1], w, Sreg=Sy)
        Dz_tpw = dip_tpw_1d(kzvec, zlim[0], zlim[1], w, Sreg=Sz)
        Dtpw = ((Dx_tpw, Sy_, Sz_),
                (Sx_, Dy_tpw, Sz_),
                (Sx_, Sy_, Dz_tpw))

        if use_mo:
            #==== Transforms to <MO|D|MO> and <MO|D|tPW> ====#
            Dmol = np.zeros((3,nmo,nmo))
            Dcross = np.zeros((3,nmo,Dcross_ao.shape[2]), dtype=complex)
            for i in range(3):
                Dmol[i,:,:] = cf_mo.T @ Dmol_ao[i,:,:] @ cf_mo
                Dcross[i,:,:] = cf_mo.T @ Dcross_ao[i,:,:]
            return Dmol, Dcross, Dtpw
        else:
            return Dmol_ao, Dcross_ao, Dtpw
    #------------------------------------------------------------------------

    #------------------------------------------------------------------------
    def _get_momentum_blocks():
        Pmol_ao = -1j * mol.intor('int1e_ipovlp')

        #==== Calculates <tPW_i|P_i|tPW_i> for i=x,y,z ====#
        Px_tpw = momentum_tpw_1d(kxvec, w, Sreg=Sx)
        Py_tpw = momentum_tpw_1d(kyvec, w, Sreg=Sy)
        Pz_tpw = momentum_tpw_1d(kzvec, w, Sreg=Sz)
        Ptpw = ((Px_tpw, Sy_, Sz_),
                (Sx_, Py_tpw, Sz_),
                (Sx_, Sy_, Pz_tpw))

        if use_mo:
            #==== Transforms to <MO|D|MO> and <MO|D|tPW> ====#
            Pmol = np.zeros((3,nmo,nmo), dtype=complex)
            Pcross = np.zeros((3,nmo,Pcross_ao.shape[2]), dtype=complex)
            for i in range(3):
                Pmol[i,:,:] = cf_mo.T @ Pmol_ao[i,:,:] @ cf_mo
                Pcross[i,:,:] = cf_mo.T @ Pcross_ao[i,:,:]
            return Pmol, Pcross, Ptpw
        else:
            return Pmol_ao, Pcross_ao, Ptpw
    #------------------------------------------------------------------------

    outputs = {}
    
    if 's' in labels0:
        time0 = time.time()
        outputs['s'] = _get_ovlp_blocks()
        print('Computation of S takes %.3f s' % (time.time() - time0), flush=True)

    if 't' in labels0:
        time0 = time.time()
        outputs['t'] = _get_kin_blocks()
        print('Computation of T takes %.3f s' % (time.time() - time0), flush=True)

    if 'v' in labels0:
        time0 = time.time()
        outputs['v'] = _get_vnuc_blocks()
        print('Computation of V takes %.3f s' % (time.time() - time0), flush=True)

    if 'd' in labels0:
        time0 = time.time()
        outputs['d'] = _get_dip_blocks()
        print('Computation of D takes %.3f s' % (time.time() - time0), flush=True)

    if 'p' in labels0:
        time0 = time.time()
        outputs['p'] = _get_momentum_blocks()
        print('Computation of P takes %.3f s' % (time.time() - time0), flush=True)

    return outputs
#============================================================


#============================================================
def get_transformed_op(labels, mol, cf_mo, cf_b, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, nu0=6,
           rtol=1e-13, atol=1e-13, rtol0=1e-10, atol0=1e-10):
    
    labels0 = labels.lower()

    Volume = (xlim[1]-xlim[0]+2*w) * (ylim[1]-ylim[0]+2*w) * (zlim[1]-zlim[0]+2*w)
    norm = np.sqrt(Volume)
    nao, nmo = cf_mo.shape
    pw_k = assemble_ks(kxvec, kyvec, kzvec)

    #==== Calculates <AO|O|tPW> for various operators O ====#
    if INTS_ALGO == 'xa':
        if 's' in labels0 or 't' in labels0 or 'p' in labels0:
            Scross_ao = aopw_xa.ao_pw_ovlp(mol, pw_k) / norm
        if 'v' in labels0:
            Vcross_ao = aopw_xa.ao_pw_pot(mol, pw_k) / norm
        if 'd' in labels0:
            Dcross_ao = aopw_xa.ao_pw_dipole(mol, pw_k) / norm
    elif INTS_ALGO == 'xn':
        with aopw_xn.prepare(mol) as opt:
            if 's' in labels0 or 't' in labels0 or 'p' in labels0:
                Scross_ao = aopw_xn.ovlp(mol, pw_k, opt=opt).T / norm
            if 'v' in labels0:
                Vcross_ao = aopw_xn.nuc(mol, pw_k, opt=opt).T / norm
            if 'd' in labels0:
                #vv aopw_xn.dipole returns (nk,3,nao) while we want (3,nao,nk).
                Dcross_ao = aopw_xn.dipole(mol, pw_k, opt=opt).transpose(1,2,0) / norm

    #==== Calculates <AO|T_i|tPW> for i=x,y,z ====#
    if 't' in labels0:
        Tcross_ao = np.array( [np.outer(np.ones(nao), pw_k[:,i]**2/2) * Scross_ao for i in range(3)] )
    if 'p' in labels0:
        Pcross_ao = np.array( [np.outer(np.ones(nao), pw_k[:,i]) * Scross_ao for i in range(3)] )

                
    Sx = ovlp_tpw_1d(kxvec, xlim[0], xlim[1], w)
    Sx_ = np.sum(Sx, axis=0)
    Sy = ovlp_tpw_1d(kyvec, ylim[0], ylim[1], w)
    Sy_ = np.sum(Sy, axis=0)
    Sz = ovlp_tpw_1d(kzvec, zlim[0], zlim[1], w)
    Sz_ = np.sum(Sz, axis=0)
    print('here2', flush=True)

    #------------------------------------------------------------------------
    def _get_transformed_ovlp():
        #==== Calculates <AO|AO> ====#
        Smol_ao = mol.intor('int1e_ovlp_sph')
        
        #==== Transforms to <MO|MO> and <MO|tPW> ====#
        time0 = time.time()
        Smol = cf_mo.T @ Smol_ao @ cf_mo
        Scross = cf_mo.T @ Scross_ao
        print('Computation of S part1 %.3f s' % (time.time() - time0), flush=True)

        #==== Calculates <tPW_i|tPW_i> for i=x,y,z ====#
        Stpw = (Sx_, Sy_, Sz_)

        time0 = time.time()
        Sout = transform_block(cf_b, Smol, Scross, Stpw)
        print('Computation of S part2 %.3f s' % (time.time() - time0), flush=True)
        return Sout
    #------------------------------------------------------------------------
    
    #------------------------------------------------------------------------
    def _get_transformed_kin():
        #==== Calculates <AO|T|AO> ====#
        Tmol_ao = - np.array( [mol.intor('int1e_ipipovlp', comp=9).reshape(3, 3, nao, nao)[i,i,:,:]
                            for i in range(3)] ) / 2

        #==== Transforms to <MO|T|MO> and <MO|T|tPW> ====#
        Tmol = np.zeros((3,nmo,nmo))
        Tcross = np.zeros((3,nmo,Tcross_ao.shape[2]), dtype=complex)
        for i in range(3):
            Tmol[i,:,:] = cf_mo.T @ Tmol_ao[i,:,:] @ cf_mo
            Tcross[i,:,:] = cf_mo.T @ Tcross_ao[i,:,:]

        #==== Calculates <tPW_i|T_i|tPW_i> for i=x,y,z ====#
        Tx_tpw = kin_tpw_1d(kxvec, w, Sreg=Sx)
        Ty_tpw = kin_tpw_1d(kyvec, w, Sreg=Sy)
        Tz_tpw = kin_tpw_1d(kzvec, w, Sreg=Sz)
        Ttpw = ((Tx_tpw, Sy_, Sz_),
                (Sx_, Ty_tpw, Sz_),
                (Sx_, Sy_, Tz_tpw))

        #==== Calculates final T in cf_b rep. ====#
        T = np.zeros((cf_b.shape[1],cf_b.shape[1]), dtype=complex)
        for i in range(3):
            T += transform_block(cf_b, Tmol[i], Tcross[i], Ttpw[i])

        return T
    #------------------------------------------------------------------------

    #------------------------------------------------------------------------
    def _get_transformed_vnuc():
        #==== Calculates <AO|V|AO> ====#
        Vmol_ao = mol.intor('int1e_nuc_sph')

        #==== Transforms to <MO|V|MO> and <MO|V|tPW> ====# 
        Vmol = cf_mo.T @ Vmol_ao @ cf_mo
        Vcross = cf_mo.T @ Vcross_ao

        #==== Calculates <tPW|V|tPW> ====#
        time0 = time.time()
        nks = (len(kxvec), len(kyvec), len(kzvec))
        qint = (kxvec[1]-kxvec[0],
                kyvec[1]-kyvec[0],
                kzvec[1]-kzvec[0])
        nM = (2*nks[0], 2*nks[1], 2*nks[2])
        Zn = mol.atom_charge(0)
        ctr = mol.atom_coord(0)
        Vcirc = pwcb.calc_vnuc_circulant_ts_bc(Zn, ctr, nks, qint, nM, w, xlim, ylim, zlim, nfactor=Volume, 
                                            nu0=nu0, rtol=rtol, atol=atol, rtol0=rtol0, atol0=atol0)
        #Vcirc = pwcb.calc_vnuc_circulant_ts(Zn, ctr, nks, qint, nM, w, xlim, ylim, zlim, nfactor=Volume, 
        #                                    nu0=nu0, rtol=rtol, atol=atol, rtol0=rtol0, atol0=atol0)
        print('Computation of vnuc Cr %.3f s' % (time.time() - time0), flush=True)

        print('Computation of VVV', flush=True)
        time0 = time.time()
        Vnuc = transform_block_toeplitz(cf_b, Vmol, Vcross, Vcirc, nks)
        print('Transformation of vnuc %.3f s' % (time.time() - time0), flush=True)
        
        return Vnuc
    #------------------------------------------------------------------------

    #------------------------------------------------------------------------
    def _get_transformed_dip():
        #==== Calculates <AO|D|AO> ====#
        Dmol_ao = mol.intor('int1e_r_sph', comp=3)

        #==== Transforms to <MO|D|MO> and <MO|D|tPW> ====#
        Dmol = np.zeros((3,nmo,nmo))
        Dcross = np.zeros((3,nmo,Dcross_ao.shape[2]), dtype=complex)
        for i in range(3):
            Dmol[i,:,:] = cf_mo.T @ Dmol_ao[i,:,:] @ cf_mo
            Dcross[i,:,:] = cf_mo.T @ Dcross_ao[i,:,:]

        #==== Calculates <tPW_i|D_i|tPW_i> for i=x,y,z ====#
        Dx_tpw = dip_tpw_1d(kxvec, xlim[0], xlim[1], w, Sreg=Sx)
        Dy_tpw = dip_tpw_1d(kyvec, ylim[0], ylim[1], w, Sreg=Sy)
        Dz_tpw = dip_tpw_1d(kzvec, zlim[0], zlim[1], w, Sreg=Sz)
        Dtpw = ((Dx_tpw, Sy_, Sz_),
                (Sx_, Dy_tpw, Sz_),
                (Sx_, Sy_, Dz_tpw))

        #==== Calculates final D in cf_b rep. ====#
        D = np.zeros((3,cf_b.shape[1],cf_b.shape[1]), dtype=complex)
        for i in range(3):
            D[i,:,:] = transform_block(cf_b, Dmol[i], Dcross[i], Dtpw[i])
            
        return D
    #------------------------------------------------------------------------

    #------------------------------------------------------------------------
    def _get_transformed_momentum():
        Pmol_ao = -1j * mol.intor('int1e_ipovlp')

        #==== Transforms to <MO|D|MO> and <MO|D|tPW> ====#
        Pmol = np.zeros((3,nmo,nmo), dtype=complex)
        Pcross = np.zeros((3,nmo,Pcross_ao.shape[2]), dtype=complex)
        for i in range(3):
            Pmol[i,:,:] = cf_mo.T @ Pmol_ao[i,:,:] @ cf_mo
            Pcross[i,:,:] = cf_mo.T @ Pcross_ao[i,:,:]

        #==== Calculates <tPW_i|P_i|tPW_i> for i=x,y,z ====#
        Px_tpw = momentum_tpw_1d(kxvec, w, Sreg=Sx)
        Py_tpw = momentum_tpw_1d(kyvec, w, Sreg=Sy)
        Pz_tpw = momentum_tpw_1d(kzvec, w, Sreg=Sz)
        Ptpw = ((Px_tpw, Sy_, Sz_),
                (Sx_, Py_tpw, Sz_),
                (Sx_, Sy_, Pz_tpw))

        #==== Calculates final D in cf_b rep. ====#
        P = np.zeros((3,cf_b.shape[1],cf_b.shape[1]), dtype=complex)
        for i in range(3):
            P[i,:,:] = transform_block(cf_b, Pmol[i], Pcross[i], Ptpw[i])

        return P
    #------------------------------------------------------------------------

    outputs = {}
    
    if 's' in labels0:
        time0 = time.time()
        outputs['s'] = _get_transformed_ovlp()
        print('Computation of S takes %.3f s' % (time.time() - time0), flush=True)

    if 't' in labels0:
        time0 = time.time()
        outputs['t'] = _get_transformed_kin()
        print('Computation of T takes %.3f s' % (time.time() - time0), flush=True)

    if 'v' in labels0:
        time0 = time.time()
        outputs['v'] = _get_transformed_vnuc()
        print('Computation of V takes %.3f s' % (time.time() - time0), flush=True)

    if 'd' in labels0:
        time0 = time.time()
        outputs['d'] = _get_transformed_dip()
        print('Computation of D takes %.3f s' % (time.time() - time0), flush=True)

    if 'p' in labels0:
        time0 = time.time()
        outputs['p'] = _get_transformed_momentum()
        print('Computation of P takes %.3f s' % (time.time() - time0), flush=True)

    return outputs
#============================================================

    
#============================================================
def compare_pyscf(mol, cf, pw_k):

    nao, nmo = cf.shape
    
    #==== Check against PySCF ====#
    compare_check = False
    if compare_check:
        #==== Compare (aa|aa) against PySCF ====#
        int2e_tp = set(['bbbb'])
        g2e_aaaa_ref = aopw_xa.int_2e(mol, pw_k, int2e_tp)
        g2e_aaaa = mol.intor('int2e_sph', aosym="s2ij")
        #^^ g2e_aaaa is a 3D array.
        # 's2ij' means the first two indices form independent pairs, nao*(nao+1)/2.
        # The last two indices covers all AOs, each has nao elements.
        print("Shape of (aa|aa) = ", g2e_aaaa.shape)
        print('\nComparing (aa|aa) against PySCF:')
        for i, int2e in enumerate(g2e_aaaa_ref):
            p, q, r, s = int2e.index
            pq = round(p * (1+p) / 2) + q
            print('%8d %4s  %24.16e  %24.16e  %24.16e' %
                  (i, int2e.type, int2e.value.real, g2e_aaaa[pq, r, s], g2e_aaaa[pq, s, r]), int2e.index)
        
        #==== Compare (mm|mm) with PySCF ====#
        g2e_mmmm_ref = aopw_xa.int2e_ao2mo(cf, g2e_aaaa_ref, mol.nao, len(pw_k))
        g2e_mmmm = ao2mo.kernel(mol, cf, intor='int2e_sph', aosym='s2ij')
        g2e_mmmm = g2e_mmmm.reshape((g2e_mmmm.shape[0]*nmo, nmo), order='C')
        print('\nComparing (mm|mm) against PySCF:')
        for i, int2e in enumerate(g2e_mmmm_ref):
            p, q, r, s = int2e.index
            pq = round(p * (1+p) / 2) + q
            pqr = pq*nmo + r
            pqs = pq*nmo + s
            print('%8d %4s  %24.16e  %24.16e  %24.16e' %
                  (i, int2e.type, int2e.value.real, g2e_mmmm[pqr, s], g2e_mmmm[pqs, r]), int2e.index)
            
    return
#============================================================


#============================================================
def analyze(mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, cf, mv=True, **kwargs):
    '''
    **kwargs accepts dictionaries of the form
      pw = {'e':np.ndarray, 'd':np.ndarray, 'sv':np.ndarray, 'nk':integer}
    where the 'e' and 'd' keys are mandatory.
    '''
    

    #--------------------------------------------------------
    def _print_ortho_tpw(Sx, Sy, Sz, check_ods):


        S_diag = np.kron(np.diag(Sx), np.kron(np.diag(Sy), np.diag(Sz)))
        ds = np.sum(S_diag)
        print('    Sum of diagonals = (%.10e, %.10ej)' % (ds.real, ds.imag), flush=True)
        
        if check_ods:
            row_shapes = (Sx.shape[0], Sy.shape[0], Sz.shape[0])
            col_shapes = (Sx.shape[1], Sy.shape[1], Sz.shape[1])
            
            max_offdiag = 0.0
            nk = Sx.shape[1] * Sy.shape[1] * Sz.shape[1] 
            for i in range(nk):
                ix, iy, iz = np.unravel_index(i, row_shapes)
                for j in range(nk):
                    jx, jy, jz = np.unravel_index(j, col_shapes)
            
                    if i > j:
                        ods0 = Sx[ix,jx] * Sy[iy,jy] * Sz[iz,jz]
                        if np.abs(ods0) > max_offdiag:
                            max_offdiag = np.abs(ods0)
                            ods = ods0

            pm = "\N{PLUS-MINUS SIGN}"
            print('    Max. absolute of off-diagonals = (%.10e, %s%.10ej)' %
                  (ods.real, pm, abs(ods.imag)), flush=True)
            
        return 
    #--------------------------------------------------------
    
    #--------------------------------------------------------
    def _print_ortho(ovlp, check_ods):
        ds = np.sum(np.diag(ovlp))
        print('    Sum of diagonals = (%.10e, %.10ej)' % (ds.real, ds.imag), flush=True)

        if check_ods:
            irow, icol = np.tril_indices_from(ovlp, k=-1)
            max_idx = np.argmax(np.abs( ovlp[irow,icol] ))
            irow_max = irow[max_idx]
            icol_max = icol[max_idx]
            ods = ovlp[irow_max, icol_max]
            pm = "\N{PLUS-MINUS SIGN}"
            print('    Max. absolute of off-diagonals = (%.10e, %s%.10ej)' %
                  (ods.real, pm, abs(ods.imag)), flush=True)
            
        return
    #--------------------------------------------------------

    #--------------------------------------------------------
    def _print_ortho_gen(cf_b, S_mol, S_cross, S_tpw:tuple):
        
        Svec = cf_b.conj().T @ mvmul_block(cf_b, S_mol, S_cross, S_tpw)
        ds = np.trace(Svec)
        
        #mask = ~np.eye(Svec.shape[0], dtype=bool)
        #ods = np.max(np.abs(Svec)[mask])

        nb = cf_b.shape[1]
        max_offdiag = 0.0
        for j in range(nb):       # loop over columns of the overlaps of cf_b
            for i in range(j):           # loop over rows of the overlaps of cf_b
                ods0 = Svec[i,j]
                if np.abs(ods0) > max_offdiag:
                    max_offdiag = np.abs(ods0)
                    ods = ods0

        pm = "\N{PLUS-MINUS SIGN}"
        print('    Sum of diagonals = (%.10e, %.10ej)' % (ds.real, ds.imag))
        print('    Max. absolute of off-diagonals = (%.10e, %s%.10ej)' % (ods.real, pm, abs(ods.imag)))
        return 
    #--------------------------------------------------------

    #--------------------------------------------------------
    def _print_ptable(M_expec, M_sqr, nstates, sv=None):
        with_sv = sv is not None
        if with_sv:
            print('%4s  %14s' % ('No.', 'S. values'), end='')
        else:
            print('%4s' % 'No.', end='')
        print('    %19s %11s     %19s %11s      %19s %11s  '%
              ('Re.<px>', 'Im.<px>', 'Re.<py>', 'Im.<py>', 'Re.<pz>', 'Im.<pz>'),
              '    %13s %11s      %13s %11s      %13s %11s  '%
              ('Re.dpx', 'Im.dpx', 'Re.dpy', 'Im.dpy', 'Re.dpz', 'Im.dpz'),
              flush=True)
        for i in range(nstates):
            sigma = np.sqrt( M_sqr[i,:] - M_expec[i,:]**2 )
            p0 = M_expec[i,:]
            if with_sv:
                print('%4d  %14.6e' % (i, sv[i]), end='')
            else:
                print('%4d' % i, end='')
            print('   (%19.11e %11.3ej)   (%19.11e %11.3ej)   (%19.11e %11.3ej)'%
                  (p0[0].real, p0[0].imag,
                   p0[1].real, p0[1].imag,
                   p0[2].real, p0[2].imag),
                  '   (%13.5e %11.3ej)   (%13.5e %11.3ej)   (%13.5e %11.3ej)'%
                  (sigma[0].real, sigma[0].imag,
                   sigma[1].real, sigma[1].imag,
                   sigma[2].real, sigma[2].imag),
                  flush=True)
        return
    #--------------------------------------------------------

    #--------------------------------------------------------
    def _print_ttable(M_expec, nstates, sv=None):
        with_sv = sv is not None
        if with_sv:
            print('%4s  %14s' % ('No.', 'S. values'), end='')
        else:
            print('%4s' % 'No.', end='')
        print('  %19s  %19s  %19s' % ('Re.<T>', 'Im.<T>', 'Re.<T> (eV)'),
              flush=True)
        for i in range(nstates):
            t0 = M_expec[i]
            if with_sv:
                print('%4d  %14.6e' % (i, sv[i]), end='')
            else:
                print('%4d' % i, end='')
            print('  %19.11e  %19.11e  %19.11e' % (t0.real, t0.imag, t0.real*27.2113860200),
                  flush=True)
        return
    #--------------------------------------------------------


    print('Using matrix-vector algorithm?', ('Yes' if mv else 'No'), flush=True)

    
    Volume = (xlim[1]-xlim[0]+2*w) * (ylim[1]-ylim[0]+2*w) * (zlim[1]-zlim[0]+2*w)
    nao, nmo = cf.shape
    nk = len(kxvec) * len(kyvec) * len(kzvec)
    print('AO-PW integral algorithm = ', INTS_ALGO)
    print('No. of GTO basis functions = ', nao, flush=True)
    print('No. of MOs = ', nmo, flush=True)
    print('No. of k points (kx,ky,kz) = ', (len(kxvec), len(kyvec), len(kzvec)), flush=True)
    print('kx bounds = %.5e and %.5e' % (kxvec[0], kxvec[-1]), flush=True)
    print('ky bounds = %.5e and %.5e' % (kyvec[0], kyvec[-1]), flush=True)
    print('kz bounds = %.5e and %.5e' % (kzvec[0], kzvec[-1]), flush=True)
    print('Norm of tPWs = %.10e' % np.sqrt(Volume), flush=True)
    print('x wall locations = %.5f and %.5f' % (xlim[0], xlim[1]), flush=True)
    print('y wall locations = %.5f and %.5f' % (ylim[0], ylim[1]), flush=True)
    print('z wall locations = %.5f and %.5f' % (zlim[0], zlim[1]), flush=True)
    print('Exponential tail 1/e width = %.10e' % w, flush=True)

    
    #==== Get the necessary operators ====#
    Sregx = ovlp_tpw_1d(kxvec, xlim[0], xlim[1], w)
    Sregy = ovlp_tpw_1d(kyvec, ylim[0], ylim[1], w)
    Sregz = ovlp_tpw_1d(kzvec, zlim[0], zlim[1], w)
    Sreg = (Sregx, Sregy, Sregz)
    kvec = (kxvec, kyvec, kzvec)
    pw_k = assemble_ks(kxvec, kyvec, kzvec)
    if mv:
        #==== Overlap matrix ====#
        S_mol = mol.intor('int1e_ovlp_sph')
        S_cross = get_ovlp_cross(mol, pw_k, xlim, ylim, zlim, w)
        Sx = np.sum(Sregx, axis=0)
        Sy = np.sum(Sregy, axis=0)
        Sz = np.sum(Sregz, axis=0)
        S_tpw = (Sx, Sy, Sz)

        #==== P matrices ====#
        P_mol = -1j * mol.intor('int1e_ipovlp')
        P_cross = get_momentum_cross(mol, pw_k, xlim, ylim, zlim, w)
        P_tpw = [None] * 3
        for icart in range(3):    # Loop over the Cartesian components of P
            kf = [np.ones((len(kvec[i]), len(kvec[i]))) for i in range(3)]
            kf0 = np.outer(np.ones(len(kvec[icart])), kvec[icart])
            kf[icart] = (kf0 + kf0.T) / 2
            P_tpw[icart] = (kf[0]*Sx, kf[1]*Sy, kf[2]*Sz)
        P_tpw = tuple(P_tpw)
        #^^ P_tpw is a tuple of tuples. The first level corresponds to the Cartesian components
        # of P: Px, Py, and Pz. The second level corresponds to the Cartesian factors needed to
        # build the corresponding first-level matrix.

        #==== P^2 matrices ====#
        P2_mol = - np.array( [mol.intor('int1e_ipipovlp', comp=9).reshape(3,3,nao,nao)[i,i,:,:]
                              for i in range(3)] )
        P2_cross = 2 * get_kin_cross_cart(mol, pw_k, xlim, ylim, zlim, w)
        P2_tpw = [None] * 3
        for icart in range(3):    # Loop over the Cartesian components of P
            P2_tpw0 = [Sx, Sy, Sz]
            P2_tpw0[icart] = 2 * kin_tpw_1d(kvec[icart], w, Sreg=Sreg[icart])
            P2_tpw[icart] = tuple(P2_tpw0)
        P2_tpw = tuple(P2_tpw)
        #^^ P_tpw is a tuple of tuples. See the above comment about P_tpw.

        #==== AO to MO transformation ====#
        #vv transform the *_mol and *_cross matrices above from AO to MO rep.
        S_mol = cf.T @ S_mol @ cf
        P_mol = np.array([cf.T @ M @ cf for M in P_mol])
        P2_mol = np.array([cf.T @ M @ cf for M in P2_mol])
        #for M in (S_mol, P_mol[0], P_mol[1], P_mol[2], P2_mol[0], P2_mol[1], P2_mol[2]):
        #    M[:] = cf.T @ M @ cf     # [:] enables in-place modification
        S_cross = cf.T @ S_cross
        P_cross = np.array([cf.T @ M for M in P_cross])
        P2_cross = np.array([cf.T @ M for M in P2_cross])
        #for M in (S_cross, P_cross[0], P_cross[1], P_cross[2], P2_cross[0], P2_cross[1], P2_cross[2]):
        #    M[:] = cf.T @ M         # [:] enables in-place modification
        
    else:
        S = get_ovlp(mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, cf=cf)
        P = get_momentum(mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, cf=cf)
        P2 = 2 * get_kin_cart(mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, Sx=Sregx, 
                              Sy=Sregy, Sz=Sregz, cf=cf)
        T = get_kin(mol, kxvec, kyvec, kzvec, xlim, ylim, zlim, w, Sx=Sregx, Sy=Sregy, 
                    Sz=Sregz, cf=cf)
        
    
    
    #==== II Orthonormality checks ====#
    print('\nI.1 Orthonormality checks of tapered PWs:', flush=True)
    if mv:
        _print_ortho_tpw(Sx, Sy, Sz, nk<=1000)
    else:
        _print_ortho(S[nmo:,nmo:], nk<=1000)

    i = 2
    for key, val in kwargs.items():
        cf_b = np.vstack((val['e'], val['d']))
        print(f'\nI.{i:d} Orthonormality checks of {key}:', flush=True)
        if mv:
            _print_ortho_gen(cf_b, S_mol, S_cross, (Sx,Sy,Sz))
        else:
            S_b = np.einsum('ij,ik,kl->jl', cf_b.conj(), S, cf_b, optimize=True)
            _print_ortho(S_b, nk<=1000)
        i += 1

        
    #==== II.1.1 <P> and sigma(P) of tPWs ====#
    if mv:
        P_expec_tpw = np.zeros((nk,3), dtype=complex)
        P2_expec_tpw = np.zeros((nk,3), dtype=complex)
        for icart in range(3):
            P_tpw0 = P_tpw[icart]   # P_tpw0 is a tuple of Cartesian factors.
            P_diags = [np.diag(P_tpw0[i]) for i in range(3)]
            P_expec_tpw[:,icart] = np.kron(P_diags[0], np.kron(P_diags[1], P_diags[2]))
    
            P2_tpw0 = P2_tpw[icart]   # P2_tpw0 is a tuple of Cartesian factors.
            P2_diags = [np.diag(P2_tpw0[i]) for i in range(3)]
            P2_expec_tpw[:,icart] = np.kron(P2_diags[0], np.kron(P2_diags[1], P2_diags[2]))
    else:
        P_expec_tpw = np.diagonal(P, axis1=1, axis2=2).T[nmo:,:]
        P2_expec_tpw = np.diagonal(P2, axis1=1, axis2=2).T[nmo:,:]

    print('\nII.1.1 Momentum expectation values and std. deviations of tapered PWs:', flush=True)
    nk_print = min(val.get('nk', nk), nk)
    _print_ptable(P_expec_tpw, P2_expec_tpw, nk_print)

    #==== II.1.2 <T> of tPWs ====#
    if mv:
        T_expec_tpw = np.sum(P2_expec_tpw, axis=1) / 2
    else:
        T_expec_tpw = np.diag(T)[nmo:]
    print('\nII.1.2 Kinetic energy expectation values of tapered PWs:', flush=True)
    _print_ttable(T_expec_tpw, nk_print)

    
    #==== II.2 <P> and sigma(P) of projected tPWs ====#
    i = 2
    for key, val in kwargs.items():
        cf_b = np.vstack((val['e'], val['d']))        
        if mv:
            normsq = expec_block(cf_b, S_mol, S_cross, S_tpw).real
            P_expec = np.zeros((cf_b.shape[1],3), dtype=complex)
            P2_expec = np.zeros((cf_b.shape[1],3), dtype=complex)
            for icart in range(3):    # Loop over the Cartesian components of P
                P_expec[:,icart] = expec_block(cf_b, P_mol[icart], P_cross[icart],
                                               P_tpw[icart]) / normsq
                P2_expec[:,icart] = expec_block(cf_b, P2_mol[icart], P2_cross[icart],
                                                P2_tpw[icart]) / normsq
        else:
            normsq = np.einsum('ij,ik,kj->j', cf_b.conj(), S, cf_b, optimize=True).real
            P_expec = np.einsum('ij,dik,kj,j->jd', cf_b.conj(), P, cf_b, 1/normsq,
                                optimize=True)
            P2_expec = np.einsum('ij,dik,kj,j->jd', cf_b.conj(), P2, cf_b, 1/normsq,
                                 optimize=True)
            
        nk_print = min(val.get('nk', cf_b.shape[1]), cf_b.shape[1])
        print(f'\nII.{i:d}.1 Momentum expectation values and std. deviations of {key}:',
              flush=True)
        _print_ptable(P_expec, P2_expec, nk_print, sv=val.get('sv', None))
        T_expec = np.sum(P2_expec, axis=1) / 2
        print(f'\nII.{i:d}.2 Kinetic energy expectation values of {key}:', flush=True)
        _print_ttable(T_expec, nk_print, sv=val.get('sv', None))    
        i += 1
    

    return
#============================================================


#====================================================#
def eval_tpw_1d(x, k, xlim, w):

    N = xlim[1] - xlim[0] + 2*w
    if x < xlim[0]:
        A = np.exp((x-xlim[0])/2/w)
    elif x >= xlim[0] and x <= xlim[1]:
        A = 1.0
    else:
        A = np.exp(-(x-xlim[1])/2/w)
        
    return A * np.exp(1j*k*x) / np.sqrt(N)
#====================================================#


#====================================================#
def eval_tpw_3d(pos, pw_k, xlim, ylim, zlim, w):

    pos = np.atleast_2d(pos)
    pw_k = np.atleast_2d(pw_k)
    bfun = np.zeros((pos.shape[0], pw_k.shape[0]), dtype=complex)
    for i, pos0 in enumerate(pos):
        for j, kvec in enumerate(pw_k):
            fx = eval_tpw_1d(pos0[0], kvec[0], xlim, w)
            fy = eval_tpw_1d(pos0[1], kvec[1], ylim, w)
            fz = eval_tpw_1d(pos0[2], kvec[2], zlim, w)
            bfun[i,j] = fx * fy * fz
            
    return bfun
#====================================================#


#====================================================#
def print_line(fname, cf_b, mol, cf, pw_k, xlim, ylim, zlim, w, eval_ax,
               line_grids, x1, x2):

    nmo = cf.shape[1]
    ax = np.array(['x', 'y', 'z'])
    assert eval_ax in ax, f'The chosen evaluation axis: {eval_ax} must be a Cartesian axis.'
    ortho = ax[ax!=eval_ax]    # ortho is the plane perpendicular to the print axis.
    bfun = np.zeros(cf.shape[1]+pw_k.shape[0], dtype=complex)

    with open(fname, 'w') as fn:
        fn.write(f'{"#":1s} x walls = [{xlim[0]:.3f}, {xlim[1]:.3f}], ' +
                 f'y walls = [{ylim[0]:.3f}, {ylim[1]:.3f}], z walls = [{zlim[0]:.3f}, {zlim[1]:.3f}]\n')
        fn.write(f'{"#":1s} Tail width = {w:.3f}\n')
        fn.write(f'{"#":1s} Print axis = {eval_ax} at {ortho[0]} = {x1:.3f} and {ortho[1]} = {x2:.3f}\n')
        #fn.write(f'{"#":1s}  {"No.":6s}  {eval_ax:14s}  {"Real part":14s}  {"Imag part":14s}\n')
        fn.write('#  %6s  %14s  %15s  %15s  %15s  %15s\n'%
                 ('No', eval_ax, 'Real MO part', 'Imag MO part', 'Real k part', 'Imag k part'))

        for i, grid in enumerate(line_grids):
            
            pos = np.zeros(3)
            pos[ax==eval_ax] = grid
            pos[ax!=eval_ax] = np.array([x1, x2])
    
            ao = mol.eval_gto('GTOval_sph', np.atleast_2d(pos))
            bfun[:nmo] = ao.dot(cf)
            wfn_mo = np.dot(cf_b[:nmo], bfun[:nmo])
            bfun[nmo:] = eval_tpw_3d(pos, pw_k, xlim, ylim, zlim, w)
            wfn_k = np.dot(cf_b[nmo:], bfun[nmo:])

            fn.write(f'{" ":1s}  {i:6d}  {grid:14.6e}  {wfn_mo.real:15.6e}  {wfn_mo.imag:15.6e}' +
                     f'  {wfn_k.real:15.6e}  {wfn_k.imag:15.6e}\n')

    return
#====================================================#


#====================================================#
def print_plane(fname, cf_b, mol, cf, pw_k, xlim, ylim, zlim, w, eval_plane,
                line_grids_x0, line_grids_x1, x2):
    '''
    eval_plane :
      Evaluation plane, e.g., xy, yz, zx, etc.
    line_grids_x0 :
      The first axis grid points on the evaluation plane. These are taken to be the grids along the
      first axis specified in eval_plane. For example, if eval_plane=zx, then line_grids_x0 contains
      grids along the z axis.
    line_grids_x1 :
      The second axis grid points on the evaluation plane. See the description of line_grids_x0 above
      for an explanation of which axis is assigned to this grid.
    x2 :
      The coordinate of the evaluation plane on the Cartesian axis orthogonal to it, e.g., if
      eval_plane=xz, then x2 is the y coordinate of the evaluation plane.
    '''

    nmo = cf.shape[1]
    ax = np.array(['x', 'y', 'z'])
    eval_plane_l = list(eval_plane)
    assert all([ev in ax for ev in list(eval_plane_l)]), f'The chosen evaluation plane: {eval_plane} ' + \
        'must be a Cartesian plane, e.g., xy, yz, zy, etc.'
    ortho = (set(ax) - set(list(eval_plane_l))).pop()
    #^^ ortho is the axis perpendicular to the evaluation plane.
    axis_label = np.array(eval_plane_l + [ortho])
    sortid = np.argsort(axis_label)

    bfun = np.zeros(cf.shape[1]+pw_k.shape[0], dtype=complex)

    #with open(fname, 'w') as fn:
    #    fn.write(f'{"#":1s} x walls = [{xlim[0]:.3f}, {xlim[1]:.3f}], ' +
    #             f'y walls = [{ylim[0]:.3f}, {ylim[1]:.3f}], z walls = [{zlim[0]:.3f}, {zlim[1]:.3f}]\n')
    #    fn.write(f'{"#":1s} Tail width = {w:.3f}\n')
    #    fn.write(f'{"#":1s} Print plane = {eval_plane} at {ortho} = {x2:.3f}\n')
    #    #fn.write(f'{"#":1s}  {"No.":6s}  {eval_ax:14s}  {"Real part":14s}  {"Imag part":14s}\n')
    #    fn.write('#  %6s  %14s  %14s  %15s  %15s  %15s  %15s\n'%
    #             ('No', axis_label[0], axis_label[1], 'Real MO part', 'Imag MO part', 'Real k part',
    #              'Imag k part'))
    #
    #    for i, grid0 in enumerate(line_grids_x0):
    #        for j, grid1 in enumerate(line_grids_x1):                
    #            pos = np.array([grid0, grid1, x2])
    #            pos = pos[sortid]
    #    
    #            ao = mol.eval_gto('GTOval_sph', np.atleast_2d(pos))
    #            bfun[:nmo] = ao.dot(cf)
    #            wfn_mo = np.dot(cf_b[:nmo], bfun[:nmo])
    #            bfun[nmo:] = eval_tpw_3d(pos, pw_k, xlim, ylim, zlim, w)
    #            wfn_k = np.dot(cf_b[nmo:], bfun[nmo:])
    #
    #            fn.write(f'{" ":1s}  {i:6d}  {grid0:14.6e}  {grid1:14.6e}  {wfn_mo.real:15.6e}' +
    #                     f'  {wfn_mo.imag:15.6e}  {wfn_k.real:15.6e}  {wfn_k.imag:15.6e}\n')
    #
    #        fn.write('\n')

    n1 = len(line_grids_x1)
    bfun = np.zeros((n1,cf.shape[1]+pw_k.shape[0]), dtype=complex)
    for i, grid0 in enumerate(line_grids_x0):
        pos = np.hstack((grid0*np.ones((n1,1)), line_grids_x1[:,None], x2*np.ones((n1,1))))
        pos = pos[:,sortid]
        time0 = time.time()
        ao = mol.eval_gto('GTOval_sph', np.atleast_2d(pos))
        bfun[:,:nmo] = ao @ cf
        wfn_mo = bfun[:,:nmo] @ cf_b[:nmo]
        print('MO = %.3f s' % (time.time() - time0), flush=True)

        time0 = time.time()
        bfun[:,nmo:] = eval_tpw_3d(pos, pw_k, xlim, ylim, zlim, w)
        wfn_k = bfun[:,nmo:] @ cf_b[nmo:]
        print('tPW = %.3f s' % (time.time() - time0), flush=True)
        for j, grid1 in enumerate(line_grids_x1):
            print('  ',i,j, flush=True)
            

    return
#====================================================#
