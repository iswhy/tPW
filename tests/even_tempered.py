import numpy as np
from scipy.linalg import eigh
from scipy.special import gamma
import tPW.tools.tools as tools



def radial_matrices(alphas: np.ndarray, l: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build normalized radial overlap S, kinetic T, and Coulomb V matrices."""
    if l < 0:
        raise ValueError("l must be >= 0")

    a = np.asarray(alphas, dtype=np.float64)
    ai = a[:, None]
    aj = a[None, :]
    s_sum = ai + aj
    prod = ai * aj

    s_mat = ((2.0 * np.sqrt(prod)) / s_sum) ** (l + 1.5)
    t_mat = s_mat * ((2.0 * l + 3.0) * prod / s_sum)

    # Exact V_ij / S_ij = -(Gamma(l + 1) / Gamma(l + 3/2)) * sqrt(alpha_i + alpha_j)
    coulomb_scale = -(gamma(l + 1.0) / gamma(l + 1.5)) * np.sqrt(s_sum)
    v_mat = coulomb_scale * s_mat

    s_mat = 0.5 * (s_mat + s_mat.T)
    t_mat = 0.5 * (t_mat + t_mat.T)
    v_mat = 0.5 * (v_mat + v_mat.T)
    return s_mat, t_mat, v_mat


def solve_canonical(h_mat: np.ndarray, s_mat: np.ndarray, cutoff: float) -> tuple[np.ndarray, int]:
    """Solve H c = E S c via canonical orthogonalization keeping eig(S) > cutoff."""
    s_evals, s_evecs = eigh(s_mat)
    #print('s_evals = ', s_evals)
    keep = s_evals > cutoff
    n_kept = int(np.sum(keep))
    if n_kept == 0:
        raise RuntimeError(f"No overlap eigenvalues exceeded cutoff={cutoff:.2e}")

    u_keep = s_evecs[:, keep]
    lam_keep = s_evals[keep]
    x_mat = u_keep / np.sqrt(lam_keep)[None, :]

    h_ortho = x_mat.T @ h_mat @ x_mat
    h_ortho = 0.5 * (h_ortho + h_ortho.T)
    evals = eigh(h_ortho, eigvals_only=True)
    return evals, n_kept


def inspect_overlap(s_mat: np.ndarray) -> dict[str, float | np.ndarray]:
    """Inspect eigenvalues and condition numbers of overlap matrix S."""
    s_evals = eigh(s_mat, eigvals_only=True)
    pos_evals = s_evals[s_evals > 0.0]
    cond_eig = float(s_evals[-1] / pos_evals[0]) if pos_evals.size > 0 else np.inf
    cond_2norm = float(np.linalg.cond(s_mat, p=2))
    return {
        "evals_asc": s_evals,
        "min_eval": float(s_evals[0]),
        "max_eval": float(s_evals[-1]),
        "cond_eig": cond_eig,
        "cond_2norm": cond_2norm,
    }


def main() -> None:
    l = 3
    n_basis = 50
    alpha_min = 1.0e-4
    alpha_max = 1.0e4

    alphas = tools.even_tempered_exp(n_basis=n_basis, alpha_min=alpha_min, alpha_max=alpha_max)
    print(alphas)
    beta_eff = (alphas[-1] / alphas[0]) ** (1.0 / (n_basis - 1))

    s_mat, t_mat, v_mat = radial_matrices(alphas, l=l)
    h_mat = t_mat + v_mat

    info = inspect_overlap(s_mat)
    s_evals = info["evals_asc"]
    assert isinstance(s_evals, np.ndarray)

    print(f"Channel l={l}, N={n_basis}, alpha in [{alphas[0]:.2e}, {alphas[-1]:.2e}], beta={beta_eff:.6f}")
    print(f"S min eigenvalue : {info['min_eval']:.6e}")
    print(f"S max eigenvalue : {info['max_eval']:.6e}")
    print(f"S cond (eigh)    : {info['cond_eig']:.6e}")
    print(f"S cond (2-norm)  : {info['cond_2norm']:.6e}")
    print("Smallest 6 S eigenvalues:", np.array2string(s_evals[:6], precision=3, suppress_small=False))
    print()

    exact_n = np.arange(1, 21, dtype=np.float64)
    exact_energies = -0.5 / (exact_n**2)
    print("Exact lowest s-wave energies (n=1..10):", np.round(exact_energies, 8))
    print()

    for tau in [1e-6, 1e-8, 1e-10, 1e-12, 1e-14, 0.0]:
        evals, n_kept = solve_canonical(h_mat, s_mat, cutoff=tau)
        bound = evals[evals < 0.0][:10]
        print(
            f"cutoff={tau:8.1e} | kept={n_kept:2d}/{n_basis:2d} | "
            f"lowest negative E={np.array2string(bound, precision=8)}"
        )


if __name__ == "__main__":
    main()
