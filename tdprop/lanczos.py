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

        cf_prev = np.hstack((np.ravel(cf), 0.0)

        
    vout = normin * v[:order+1,:].T @ cf

    return vout, error, order
#=============================================================
