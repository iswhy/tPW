import argparse
import numpy as np
from scipy import constants, signal as sp_signal
import matplotlib.pyplot as plt


def time_step_to_seconds(dt: float, time_unit: str) -> float:
    """Convert time step dt from specified units to SI seconds."""
    unit = time_unit.lower()
    if unit in ("s", "sec", "seconds"):
        return dt
    if unit in ("fs", "femtoseconds"):
        return dt * 1e-15
    if unit in ("as", "attoseconds"):
        return dt * 1e-18
    if unit in ("ps", "picoseconds"):
        return dt * 1e-12
    if unit in ("au", "a.u.", "atomic"):
        hartree_j = constants.physical_constants["Hartree energy"][0]
        return dt * (constants.hbar / hartree_j)
    raise ValueError(
        f"Unsupported time unit '{time_unit}'. "
        "Use one of: fs, as, ps, s, au."
    )


def get_window_weights(n_samples: int, window_name: str, tukey_alpha: float = 0.25) -> np.ndarray:
    """Return window weights of length n_samples and coherent-gain normalization factor."""
    name = window_name.lower()
    if name == "none":
        weights = np.ones(n_samples, dtype=np.float64)
    elif name == "hann":
        weights = np.hanning(n_samples)
    elif name == "hamming":
        weights = np.hamming(n_samples)
    elif name == "blackman":
        weights = np.blackman(n_samples)
    elif name == "tukey":
        if not (0.0 <= tukey_alpha <= 1.0):
            raise ValueError("--tukey-alpha must be between 0.0 and 1.0.")
        weights = sp_signal.windows.tukey(n_samples, alpha=tukey_alpha)
    else:
        raise ValueError(
            f"Unsupported window '{window_name}'. "
            "Use one of: none, hann, hamming, blackman, tukey."
        )

    # Coherent gain sum preserves steady-tone peak amplitude
    norm_sum = float(np.sum(weights))
    if norm_sum <= 0.0:
        raise ValueError("Window sum is non-positive; check window parameters.")
    return weights, norm_sum


def pad_trailing_zeros(signal: np.ndarray, pad_factor: float) -> tuple[np.ndarray, int]:
    """Append round(N * pad_factor) zeros after the input signal."""
    if pad_factor < 0:
        raise ValueError("--pad-factor must be non-negative.")
    n_in = signal.size
    n_pad = int(round(n_in * pad_factor))
    if n_pad == 0:
        return signal.copy(), 0
    padded = np.concatenate([signal, np.zeros(n_pad, dtype=signal.dtype)])
    return padded, n_pad


def compute_ft_in_ev(
    signal: np.ndarray,
    dt_sec: float,
    pad_factor: float = 0.0,
    deriv_order: int = 0,
    no_phase_shift: bool = False,
    window_name: str = "none",
    tukey_alpha: float = 0.25,
    unwrap_phase: bool = False,
):
    """Compute one-sided/positive-energy FFT with windowing, zero-padding, and derivative."""
    if deriv_order not in (0, 1, 2):
        raise ValueError("--deriv must be 0, 1, or 2.")

    n_in = signal.size
    if n_in < 2:
        raise ValueError("Input signal must contain at least 2 time samples.")

    weights, norm_sum = get_window_weights(n_in, window_name, tukey_alpha=tukey_alpha)
    windowed_signal = signal * weights

    padded_signal, n_pad = pad_trailing_zeros(windowed_signal, pad_factor)
    n_fft = padded_signal.size

    # Frequency step df in Hz, linear frequencies nu in Hz, and angular frequency omega in rad/s
    df_hz = 1.0 / (n_fft * dt_sec)
    freqs_hz = np.fft.rfftfreq(n_fft, d=dt_sec)
    omega = 2.0 * np.pi * freqs_hz

    # Convert frequency (Hz) to photon energy (eV): E = h * nu / e
    energy_ev = (constants.h * freqs_hz) / constants.e
    de_ev = (constants.h * df_hz) / constants.e

    # Normalize by coherent window sum so peak amplitudes remain comparable across windows
    ft = np.fft.rfft(padded_signal) / norm_sum

    if deriv_order > 0:
        multiplier = (omega ** deriv_order) if no_phase_shift else ((1j * omega) ** deriv_order)
        ft = ft * multiplier

    magnitude = np.abs(ft)
    phase = np.angle(ft)
    if unwrap_phase:
        phase = np.unwrap(phase)

    return energy_ev, de_ev, magnitude, phase, n_pad, n_fft


def plot_ft_to_pdf(
    energy_ev: np.ndarray,
    magnitude: np.ndarray,
    phase: np.ndarray,
    max_energy_ev: float,
    output_pdf: str,
    linear_mag: bool = False,
    deriv_order: int = 0,
    unwrap_phase: bool = False,
) -> None:
    """Plot magnitude and phase vs. photon energy (eV) and export to PDF."""
    mask = energy_ev <= max_energy_ev
    if not np.any(mask):
        raise ValueError(
            f"No frequency bins fall at or below max_energy_ev={max_energy_ev} eV "
            f"(max available: {energy_ev[-1]:.4g} eV)."
        )

    e_sub = energy_ev[mask]
    mag_sub = magnitude[mask]
    phase_sub = phase[mask]

    fig, (ax_mag, ax_phase) = plt.subplots(
        2, 1, sharex=True, figsize=(7.5, 6.0), constrained_layout=True
    )

    mag_label = (
        "Magnitude $|\\tilde{y}(E)|$"
        if deriv_order == 0
        else f"Magnitude (deriv n={deriv_order})"
    )
    title_text = (
        "Fourier Transform of Column 4"
        if deriv_order == 0
        else f"Fourier Transform of Column 4 (Derivative Order n={deriv_order})"
    )

    ax_mag.plot(e_sub, mag_sub, lw=1.2)
    ax_mag.set_ylabel(mag_label)
    ax_mag.set_title(title_text)
    if linear_mag:
        ax_mag.set_yscale("linear")
    else:
        ax_mag.set_yscale("log")
        positive_mag = mag_sub[mag_sub > 0]
        if positive_mag.size > 0:
            floor = np.min(positive_mag) * 0.5
            ax_mag.set_ylim(bottom=floor)
    ax_mag.grid(True, which="both" if not linear_mag else "major", alpha=0.3)

    ax_phase.plot(e_sub, phase_sub, lw=1.2)
    ax_phase.set_xlabel("Photon Energy (eV)")
    ax_phase.set_ylabel("Unwrapped Phase (rad)" if unwrap_phase else "Phase (rad)")
    if not unwrap_phase:
        ax_phase.set_ylim(-np.pi - 0.15, np.pi + 0.15)
    ax_phase.grid(True, alpha=0.3)

    fig.savefig(output_pdf, format="pdf")
    plt.close(fig)


def main():
    '''
    Example usage:
    python ftsp.py run.obs --dt 0.2 --time-unit as --max-ev 200.0 --window hann --pad-factor 2.5 --deriv 2 --unwrap-phase -o run.acc.pdf
    '''

    parser = argparse.ArgumentParser(
        description="Plot magnitude and phase of the FT of column 4 vs. energy in eV."
    )
    parser.add_argument("input_file", help="Path to 4-column temporal .txt file")
    parser.add_argument(
        "--dt", type=float, required=True, help="Time step interval between rows"
    )
    parser.add_argument(
        "--time-unit",
        default="fs",
        help="Unit of --dt: fs (default), as, ps, s, or au",
    )
    parser.add_argument(
        "--max-ev",
        type=float,
        required=True,
        help="Maximum photon energy (frequency) to plot in eV",
    )
    parser.add_argument(
        "--window",
        default="none",
        choices=["none", "hann", "hamming", "blackman", "tukey"],
        help="Window function applied before zero-padding (default: none)",
    )
    parser.add_argument(
        "--tukey-alpha",
        type=float,
        default=0.25,
        help="Taper fraction alpha for Tukey window in [0.0, 1.0] (default: 0.25)",
    )
    parser.add_argument(
        "--pad-factor",
        type=float,
        default=0.0,
        help=(
            "Append round(N * pad_factor) trailing zeros before the FT "
            "(default: 0.0)"
        ),
    )
    parser.add_argument(
        "--deriv",
        type=int,
        choices=[0, 1, 2],
        default=0,
        help="Derivative order n for FT: 0 (original), 1 (first), or 2 (second)",
    )
    parser.add_argument(
        "--no-phase-shift",
        action="store_true",
        help="Multiply by real omega**n instead of (1j * omega)**n",
    )
    parser.add_argument(
        "--unwrap-phase",
        action="store_true",
        help="Unwrap phase across energy bins to remove 2*pi jumps",
    )
    parser.add_argument(
        "--linear-mag",
        action="store_true",
        help="Plot magnitude on a linear y-axis instead of the default log scale",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="ft_spectrum.pdf",
        help="Output PDF filename (default: ft_spectrum.pdf)",
    )
    args = parser.parse_args()

    data = np.loadtxt(args.input_file)
    if data.ndim != 2 or data.shape[1] < 4:
        raise ValueError(
            f"Expected at least 4 columns in '{args.input_file}', "
            f"got shape {data.shape}."
        )

    signal = data[:, 3]  # 0-indexed: 3 is the 4th column
    dt_sec = time_step_to_seconds(args.dt, args.time_unit)
    energy_ev, de_ev, magnitude, phase, n_pad, n_fft = compute_ft_in_ev(
        signal,
        dt_sec,
        pad_factor=args.pad_factor,
        deriv_order=args.deriv,
        no_phase_shift=args.no_phase_shift,
        window_name=args.window,
        tukey_alpha=args.tukey_alpha,
        unwrap_phase=args.unwrap_phase,
    )

    nyquist_ev = energy_ev[-1]
    scale_mode = "linear" if args.linear_mag else "log"
    print(f"Input samples (N): {signal.size}")
    print(f"Window function:   {args.window}")
    print(f"Trailing zeros:    {n_pad} (factor: {args.pad_factor})")
    print(f"Total FFT length:  {n_fft}")
    print(f"Derivative order:  {args.deriv}")
    print(f"Phase unwrapped:   {args.unwrap_phase}")
    print(f"Energy step (dE):  {de_ev:.6e} eV")
    print(f"Nyquist limit:     {nyquist_ev:.6e} eV")
    print(f"Magnitude scale:   {scale_mode}")
    print(f"Saving PDF to:     {args.output}")

    plot_ft_to_pdf(
        energy_ev=energy_ev,
        magnitude=magnitude,
        phase=phase,
        max_energy_ev=args.max_ev,
        output_pdf=args.output,
        linear_mag=args.linear_mag,
        deriv_order=args.deriv,
        unwrap_phase=args.unwrap_phase,
    )


if __name__ == "__main__":
    main()
