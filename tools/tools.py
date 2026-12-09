import numpy as np
from scipy.linalg import eigh



#==========================================================
def even_tempered_exp(n_basis, alpha_min, alpha_max=None, beta=None):
    """Generate alpha_k = alpha_min * beta**k for k = 0, ..., n_basis - 1."""
    
    if n_basis < 1:
        raise ValueError("n_basis must be >= 1")
    if alpha_min <= 0.0:
        raise ValueError("alpha_min must be > 0")
    if beta is not None and alpha_max is not None:
        raise ValueError("Specify either alpha_max or beta, not both.")
    if beta is None and alpha_max is None:
        raise ValueError("Specify either alpha_max or beta.")

    if n_basis == 1:
        return np.array([alpha_min], dtype=np.float64)

    if alpha_max is not None:
        if alpha_max <= alpha_min:
            raise ValueError("alpha_max must be > alpha_min")
        beta_eff = (alpha_max / alpha_min) ** (1.0 / (n_basis - 1))
    else:
        assert beta is not None
        if beta <= 1.0:
            raise ValueError("beta must be > 1")
        beta_eff = beta

    k = np.arange(n_basis, dtype=np.float64)
    return alpha_min * (beta_eff**k)
#==========================================================


#==========================================================
def _inv_sqrt_sym(mat: np.ndarray, floor: float = 1e-14) -> np.ndarray:
    """Compute mat^(-1/2) for a small symmetric positive-definite matrix."""
    # Symmetrize explicitly to avoid tiny numerical skew
    mat_sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(mat_sym)
    if np.any(eigvals <= floor):
        raise ValueError(
            f"Projected matrix has non-positive or near-zero eigenvalue "
            f"(min={eigvals.min():.3e}); check conditioning of S."
        )
    inv_sqrt_vals = 1.0 / np.sqrt(eigvals)
    return (eigvecs * inv_sqrt_vals) @ eigvecs.T
#==========================================================


#==========================================================
def apply_symm_X_v2(
    s_matvec,
    V: np.ndarray,
    num_blocks: int,
    floor: float = 1e-14,
) -> np.ndarray:
    """
    Approximate S^(-1/2) @ V via lean Block Lanczos without storing S^(-1/2).

    Parameters
    ----------
    s_matvec : callable
        Function taking W of shape (N, p) and returning S @ W of shape (N, p).
    V : ndarray, shape (N, p)
        Input block of p column vectors.
    num_blocks : int
        Number of Lanczos block steps m (projected size is m * p).
    floor : float
        Minimum allowed eigenvalue of the projected block-tridiagonal matrix T.

    Returns
    -------
    Y : ndarray, shape (N, p)
        Approximation to S^(-1/2) @ V.
    """
    n, p = V.shape

    Q_prev = None
    B_prev = None
    Q_curr, R_0 = np.linalg.qr(V, mode="reduced")

    Q_blocks = [Q_curr]
    A_blocks = []
    B_blocks = []

    for j in range(num_blocks):
        W = s_matvec(Q_curr)
        if Q_prev is not None:
            W = W - Q_prev @ B_prev.T

        A_j = Q_curr.T @ W
        A_blocks.append(A_j)

        if j < num_blocks - 1:
            R_j = W - Q_curr @ A_j
            Q_next, B_j = np.linalg.qr(R_j, mode="reduced")
            B_blocks.append(B_j)
            Q_prev, B_prev, Q_curr = Q_curr, B_j, Q_next
            Q_blocks.append(Q_curr)

    m = len(Q_blocks)
    T = np.zeros((m * p, m * p), dtype=np.result_type(V.dtype, np.float64))
    for j in range(m):
        sl = slice(j * p, (j + 1) * p)
        T[sl, sl] = A_blocks[j]
        if j < m - 1:
            sl_next = slice((j + 1) * p, (j + 2) * p)
            T[sl, sl_next] = B_blocks[j]
            T[sl_next, sl] = B_blocks[j].T

    T_sym = 0.5 * (T + T.T)
    eigvals, eigvecs = np.linalg.eigh(T_sym)
    if np.any(eigvals <= floor):
        raise ValueError(
            f"Projected matrix T has non-positive or near-zero eigenvalue "
            f"(min={eigvals.min():.3e})."
        )

    rhs = np.zeros((m * p, p), dtype=T.dtype)
    rhs[:p, :] = R_0
    proj_coeffs = (eigvecs * (1.0 / np.sqrt(eigvals))) @ (eigvecs.T @ rhs)

    Q_all = np.hstack(Q_blocks)
    return Q_all @ proj_coeffs
#==========================================================


#==========================================================
def apply_symm_X(
    s_matvec,
    V: np.ndarray,
    num_blocks: int,
    reorth: bool = True,
) -> np.ndarray:
    """
    Approximate S^(-1/2) @ V using Block Lanczos without forming S^(-1/2).

    Parameters
    ----------
    s_matvec : callable
        Function taking an (N, p) array W and returning S @ W with shape (N, p).
    V : ndarray, shape (N, p)
        Block of p input column vectors.
    num_blocks : int
        Number of block Lanczos steps m (projected size is m * p).
    reorth : bool
        If True, apply two-pass re-orthogonalization against previous Q blocks.

    Returns
    -------
    Y : ndarray, shape (N, p)
        Approximation to S^(-1/2) @ V.
    """
    if V.ndim != 2:
        raise ValueError("V must be a 2D array of shape (N, p).")
    n, p = V.shape
    if num_blocks < 1:
        raise ValueError("num_blocks must be >= 1.")

    # Step 1: Orthonormalize initial block V = Q_1 @ R_0
    Q_1, R_0 = np.linalg.qr(V, mode="reduced")

    Q_blocks = [Q_1]
    A_blocks = []
    B_blocks = []

    for j in range(num_blocks):
        Q_curr = Q_blocks[j]
        W = s_matvec(Q_curr)

        if j > 0:
            W = W - Q_blocks[j - 1] @ B_blocks[j - 1].T

        A_j = Q_curr.T @ W
        A_blocks.append(A_j)
        R_j = W - Q_curr @ A_j

        # Re-orthogonalize against all prior Q blocks for numerical stability
        if reorth:
            for _ in range(2):
                for Q_prev in Q_blocks:
                    coeff = Q_prev.T @ R_j
                    R_j = R_j - Q_prev @ coeff

        if j < num_blocks - 1:
            Q_next, B_j = np.linalg.qr(R_j, mode="reduced")
            # Ensure positive diagonal on B_j for standard convention
            signs = np.sign(np.diag(B_j))
            signs[signs == 0] = 1.0
            Q_next = Q_next * signs
            B_j = B_j * signs[:, None]

            Q_blocks.append(Q_next)
            B_blocks.append(B_j)

            #print(j, 'norm R_J = ', np.linalg.norm(R_j))
            #print('   sv B_j = ', np.linalg.svd(B_j, compute_uv=False))

    # Assemble symmetric block-tridiagonal matrix T_m of shape (m*p, m*p)
    m = len(Q_blocks)
    T = np.zeros((m * p, m * p), dtype=np.result_type(V.dtype, np.float64))
    for j in range(m):
        sl = slice(j * p, (j + 1) * p)
        T[sl, sl] = A_blocks[j]
        if j < m - 1:
            sl_next = slice((j + 1) * p, (j + 2) * p)
            T[sl, sl_next] = B_blocks[j]
            T[sl_next, sl] = B_blocks[j].T

    # Build rhs = T^(-1/2) @ [R_0; 0; ...; 0]
    rhs = np.zeros((m * p, p), dtype=T.dtype)
    rhs[:p, :] = R_0
    T_inv_sqrt = _inv_sqrt_sym(T)
    proj_coeffs = T_inv_sqrt @ rhs

    # Map back: Y = sum_{j=0}^{m-1} Q_j @ proj_coeffs[j*p:(j+1)*p]
    Y = np.zeros((n, p), dtype=T.dtype)
    for j in range(m):
        sl = slice(j * p, (j + 1) * p)
        Y += Q_blocks[j] @ proj_coeffs[sl, :]

    return Y
#==========================================================


#============================================================
def apply_3kron_mat(A, B, C, M):

    mA, nA = A.shape
    mB, nB = B.shape
    mC, nC = C.shape
    _, c = M.shape

    # 1. Reshape M to (nA, nB, nC, c) and swap axis 2 and 3 -> (nA, nB, c, nC)
    #    Batched matmul with C.T of shape (nC, mC) yields (nA, nB, c, mC).
    #    Swap back -> (nA, nB, mC, c).
    tA = np.swapaxes(M.reshape(nA, nB, nC, c).swapaxes(2, 3) @ C.T, 2, 3)

    # 2. Contract mode 2: move axis 1 (nB) to end -> (nA, mC, c, nB),
    #    multiply by B.T (nB, mB) -> (nA, mC, c, mB), move axis -1 to 1 -> (nA, mB, mC, c).
    tB = np.moveaxis(np.moveaxis(tA, 1, -1) @ B.T, -1, 1)

    # 3. Contract mode 1: move axis 0 (nA) to end -> (mB, mC, c, nA),
    #    multiply by A.T (nA, mA) -> (mB, mC, c, mA), move axis -1 to 0 -> (mA, mB, mC, c).
    y = np.moveaxis(np.moveaxis(tB, 0, -1) @ A.T, -1, 0)

    return y.reshape(mA * mB * mC, c)
#============================================================


#==========================================================
def apply_Sproj(vin, Sx, Sy, Sz, S_cross):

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
    vout = apply_3kron_mat(Sx, Sy, Sz, vin)     # Calculate S_tpw vin where S_tpw is half-normalized.
    vout += - S_cross.conj().T @ (S_cross @ vin)
    
    if ndim == 0:
        return vout.item()
    elif ndim == 1:
        return np.ravel(vout)
    elif ndim == 2:
        return vout

    return vout
#==========================================================
