

import numpy as np
from scipy.special import erfcx


#=====================================================================
def calc_G0(t, c, xR, xL, q):
    t_arr = np.asarray(t, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.complex128)

    # Right-align q's leading axes with t's axes:
    # e.g., q shape (M,) and t shape (K,) -> q_b (M, 1), t_b (1, K) -> out (M, K)
    q_b = q_arr.reshape(q_arr.shape + (1,) * t_arr.ndim)
    t_b = t_arr.reshape((1,) * q_arr.ndim + t_arr.shape)

    out_shape = np.broadcast_shapes(q_b.shape, t_b.shape)
    q_full = np.broadcast_to(q_b, out_shape)
    t_full = np.broadcast_to(t_b, out_shape)
    maskt0 = np.abs(t_full) < 1e-12
    masktn0 = ~maskt0

    G0 = np.zeros(out_shape, dtype=np.complex128)

    # ==== When t != 0 ====
    if np.any(masktn0):
        tn = t_full[masktn0]
        qn = q_full[masktn0]

        aR = tn*(xR-c) - 1j*qn / (2*tn)
        aL = tn*(c-xL) + 1j*qn / (2*tn)

        term_main = (np.sqrt(np.pi) / tn) * np.exp(1j*qn*c - (qn**2) / (4*tn**2))
        term_edges = -(np.sqrt(np.pi) / (2*tn)) * (
            np.exp(1j*qn*xL - (tn**2)*((xL - c)**2))*erfcx(aL)
            + np.exp(1j*qn*xR - (tn**2)*((xR - c)**2))*erfcx(aR)
        )
        G0[masktn0] = term_main + term_edges

    # ==== When t == 0 ====
    if np.any(maskt0):
        q0 = q_full[maskt0]
        q_zero = np.abs(q0) < 1e-12
        q_nzero = ~q_zero

        out_t0 = np.empty_like(q0, dtype=np.complex128)
        if np.any(q_zero):
            out_t0[q_zero] = np.complex128(xR - xL + 0j)
        if np.any(q_nzero):
            qn0 = q0[q_nzero]
            out_t0[q_nzero] = (np.exp(1j*qn0*xR) - np.exp(1j*qn0*xL)) / (1j*qn0)

        G0[maskt0] = out_t0

    return G0
#=====================================================================


#=====================================================================
def calc_GL(t, c, xL, w, q):

    t_arr = np.asarray(t, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.complex128)

    # Right-align q's leading axes with t's axes:
    # e.g., q shape (M,) and t shape (K,) -> q_b (M, 1), t_b (1, K) -> out (M, K)
    q_b = q_arr.reshape(q_arr.shape + (1,) * t_arr.ndim)
    t_b = t_arr.reshape((1,) * q_arr.ndim + t_arr.shape)

    out_shape = np.broadcast_shapes(q_b.shape, t_b.shape)
    q_full = np.broadcast_to(q_b, out_shape)
    t_full = np.broadcast_to(t_b, out_shape)
    maskt0 = np.abs(t_full) < 1e-12
    masktn0 = ~maskt0

    GL = np.zeros(out_shape, dtype=np.complex128)

    # ==== When t != 0 ====
    if np.any(masktn0):
        tn = t_full[masktn0]
        qn = q_full[masktn0]
        #print('jjj', tn.shape, c.shape, xL.shape)
        aL = tn*(c-xL) + (1/w + 1j*qn) / (2*tn)
        GL[masktn0] = np.sqrt(np.pi) / 2 / tn * np.exp(1j*qn*xL - tn**2*(xL-c)**2) * erfcx(aL)

    # ==== When t == 0 ====
    if np.any(maskt0):
        q0 = q_full[maskt0]
        GL[maskt0] = np.exp(1j*q0*xL) / (1/w+1j*q0)
        
    return GL
#=====================================================================


#=====================================================================
def calc_GR(t, c, xR, w, q):

    t_arr = np.asarray(t, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.complex128)

    # Right-align q's leading axes with t's axes:
    # e.g., q shape (M,) and t shape (K,) -> q_b (M, 1), t_b (1, K) -> out (M, K)
    q_b = q_arr.reshape(q_arr.shape + (1,) * t_arr.ndim)
    t_b = t_arr.reshape((1,) * q_arr.ndim + t_arr.shape)

    out_shape = np.broadcast_shapes(q_b.shape, t_b.shape)
    q_full = np.broadcast_to(q_b, out_shape)
    t_full = np.broadcast_to(t_b, out_shape)
    maskt0 = np.abs(t_full) < 1e-12
    masktn0 = ~maskt0

    GR = np.zeros(out_shape, dtype=np.complex128)

    # ==== When t != 0 ====
    if np.any(masktn0):
        tn = t_full[masktn0]
        qn = q_full[masktn0]
        aR = tn*(xR-c) + (1/w - 1j*qn) / (2*tn)
        GR[masktn0] = np.sqrt(np.pi) / 2 / tn * np.exp(1j*qn*xR - tn**2*(xR-c)**2) * erfcx(aR)

    # ==== When t == 0 ====
    if np.any(maskt0):
        q0 = q_full[maskt0]
        GR[maskt0] = np.exp(1j*q0*xR) / (1/w-1j*q0)
        
    return GR
#=====================================================================


#=====================================================================
def calc_E(t, c, xL, xR, w, q):

    a1 = calc_GL(t, c, xL, w, q)
    a2 = calc_G0(t, c, xR, xL, q)
    a3 = calc_GR(t, c, xR, w, q)
    return a1 + a2 + a3
#=====================================================================


#=====================================================================
def calc_F(t, c, xlim, ylim, zlim, w, qx, qy, qz, smallt=False, nfactor=1.0):

    '''
    Calculates F(t) = E_x(t) E_y(t) E_z(t) or its small-t part for arbitrary q.

    smallt:
      If True, only the small-t part is returned. In this case, q must be a nonzero
      vector for if it is zero, F(t) does not separate into small-t and large-t
      parts.

    WARNING:
    This function does not check if q is nonzero, so the user is responsible
    in ensuring this condition.
    '''
    
#    if np.ndim(t) == 0:
#        tt = np.array([t])
#    else:
#        tt = np.ravel(t)

    print('t shape = ', t.shape)

    t_arr = np.asarray(t, dtype=np.float64)
    qn2 = qx**2 + qy**2 + qz**2
    qn2_arr = np.asarray(qn2, dtype=np.complex128)
    qc = qx*c[0] + qy*c[1] + qz*c[2]
    qc_arr = np.asarray(qc, dtype=np.complex128)
    
    # Right-align q's leading axes with t's axes:
    # e.g., q shape (M,) and t shape (K,) -> q_b (M, 1), t_b (1, K) -> out (M, K)
    t_b = t_arr.reshape((1,) * qn2_arr.ndim + t_arr.shape)
    qn2_b = qn2_arr.reshape(qn2_arr.shape + (1,) * t_arr.ndim)
    qc_b = qc_arr.reshape(qc_arr.shape + (1,) * t_arr.ndim)

    print('shapes = ', qn2_b.shape, t_b.shape)
    out_shape = np.broadcast_shapes(qn2_b.shape, t_b.shape)

        
    wallL = (xlim[0], ylim[0], zlim[0])
    wallR = (xlim[1], ylim[1], zlim[1])
    print('outshape = ', out_shape)
    F = np.zeros(out_shape, dtype=np.complex128)
    qvecs = (qx, qy, qz)
    for i in range(3):
        F *= calc_E(t, c[i], wallL[i], wallR[i], w, qvecs[i])

    #==== Removing the large-t part ====#
    if smallt:
        t_full = np.broadcast_to(t_b, out_shape)
        qn2_full = np.broadcast_to(qn2_b, out_shape)
        qc_full = np.broadcast_to(qc_b, out_shape)
        maskt0 = np.abs(t_full) < 1e-12
        masktn0 = ~maskt0

        tn = t_full[masktn0]
        qn2n = qn2_full[masktn0]
        qcn = qc_full[masktn0]
    
        #vv F calculated above contains the exact small-t and large-t parts. Below, the
        # large-t part is substracted out. The large-t part corresponds to the integral
        # over the whole space, that means it is undefined when |q| = 0.
        assert all([qsquared >= 1E-12 for qsquared in np.ravel(qn2n)])
        #assert np.linalg.norm(q) >= 1E-12, 'When smallt is True, q must be nonzero.'
        #maskt0 = np.abs(tt) < 1E-12
        #masktn0 = np.abs(tt) >= 1E-12
        
        F[masktn0] -= np.sqrt(np.pi**3) / tn**3 * np.exp(1j*qcn - qn2n/(4*tn**2))
        F[maskt0] -= 0.0

        
    return F / nfactor
#=====================================================================

