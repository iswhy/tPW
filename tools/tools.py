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
