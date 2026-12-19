import argparse
import numpy as np
from scipy import constants, signal as sp_signal
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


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


def get_window_weights(n_samples: int, window_name: str, tukey_alpha: float = 0.25) -> tuple[np.ndarray, float]:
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

    df_hz = 1.0 / (n_fft * dt_sec)
    freqs_hz = np.fft.rfftfreq(n_fft, d=dt_sec)
    omega = 2.0 * np.pi * freqs_hz

    energy_ev = (constants.h * freqs_hz) / constants.e
    de_ev = (constants.h * df_hz) / constants.e

    ft = np.fft.rfft(padded_signal) / norm_sum

    if deriv_order > 0:
        multiplier = (omega ** deriv_order) if no_phase_shift else ((1j * omega) ** deriv_order)
        ft = ft * multiplier

    magnitude = np.abs(ft)
    phase = np.angle(ft)
    if unwrap_phase:
        phase = np.unwrap(phase)

    return energy_ev, de_ev, magnitude, phase, n_pad, n_fft


def compute_gabor_transform(
    signal: np.ndarray,
    dt_sec: float,
    sigma_sec: float,
    pad_factor: float = 0.0,
    deriv_order: int = 0,
    no_phase_shift: bool = False,
    unwrap_phase: bool = False,
    shift_step_samples: int = 1,
):
    """Compute Gabor transform by sliding a Gaussian window of width sigma_sec and calling compute_ft_in_ev."""
    if sigma_sec <= 0.0:
        raise ValueError("Gaussian window width must be positive.")
    if shift_step_samples < 1:
        raise ValueError("Shift step must be at least 1 sample.")

    n_in = signal.size
    if n_in < 2:
        raise ValueError("Input signal must contain at least 2 time samples.")

    t_sec = np.arange(n_in, dtype=np.float64) * dt_sec
    shift_indices = np.arange(0, n_in, shift_step_samples, dtype=int)
    shifts_sec = t_sec[shift_indices]

    mag_list = []
    phase_list = []
    energy_ev = None
    de_ev = None

    for tau_sec in shifts_sec:
        print(f'  {tau_sec:.6e}/{shifts_sec[-1]:.6e}', flush=True)
        gauss_w = np.exp(-0.5 * ((t_sec - tau_sec) / sigma_sec) ** 2)
        gauss_sum = float(np.sum(gauss_w))
        if gauss_sum <= 0.0:
            raise ValueError("Gaussian window sum underflowed.")

        e_grid, d_e, mag_raw, ph_raw, _, _ = compute_ft_in_ev(
            signal=signal * gauss_w,
            dt_sec=dt_sec,
            pad_factor=pad_factor,
            deriv_order=deriv_order,
            no_phase_shift=no_phase_shift,
            window_name="none",
            unwrap_phase=unwrap_phase,
        )
        energy_ev = e_grid
        de_ev = d_e
        mag_list.append(mag_raw * (n_in / gauss_sum))
        phase_list.append(ph_raw)

    gabor_mag = np.column_stack(mag_list)
    gabor_phase = np.column_stack(phase_list)
    return shifts_sec, energy_ev, de_ev, gabor_mag, gabor_phase


def plot_gabor_to_pdf(
    shifts_sec: np.ndarray,
    energy_ev: np.ndarray,
    gabor_mag: np.ndarray,
    max_energy_ev: float,
    output_pdf: str,
    col_num: int = 4,
    linear_mag: bool = False,
    deriv_order: int = 0,
) -> None:
    """Plot 2D Gabor spectrogram (x = Gaussian window shift in fs, y = energy in eV) to PDF."""
    mask = energy_ev <= max_energy_ev
    if not np.any(mask):
        raise ValueError(
            f"No frequency bins fall at or below max_energy_ev={max_energy_ev} eV "
            f"(max available: {energy_ev[-1]:.4g} eV)."
        )

    e_sub = energy_ev[mask]
    mag_sub = gabor_mag[mask, :]
    shifts_fs = shifts_sec * 1e15

    fig, ax = plt.subplots(figsize=(8.0, 5.5), constrained_layout=True)

    if linear_mag:
        z_data = mag_sub
        cbar_label = (
            f"Magnitude $|G_{{{col_num}}}(\\tau, E)|$"
            if deriv_order == 0
            else f"Magnitude Col {col_num} (n={deriv_order})"
        )
        mesh = ax.pcolormesh(shifts_fs, e_sub, z_data, shading="auto", cmap="viridis")
    else:
        positive = mag_sub[mag_sub > 0]
        floor = (np.min(positive) * 0.5) if positive.size > 0 else 1e-30
        z_data = np.maximum(mag_sub, floor)
        cbar_label = (
            f"Magnitude $|G_{{{col_num}}}(\\tau, E)|$ (log)"
            if deriv_order == 0
            else f"Magnitude Col {col_num} (n={deriv_order}, log)"
        )
        mesh = ax.pcolormesh(
            shifts_fs,
            e_sub,
            z_data,
            shading="auto",
            cmap="inferno",
            norm=LogNorm(vmin=floor, vmax=max(np.max(z_data), floor * 10.0)),
        )

    title_text = (
        f"Gabor Transform of Column {col_num}"
        if deriv_order == 0
        else f"Gabor Transform of Column {col_num} (Derivative Order n={deriv_order})"
    )
    ax.set_title(title_text)
    ax.set_xlabel("Gaussian Window Shift (fs)")
    ax.set_ylabel("Photon Energy (eV)")
    ax.set_ylim(bottom=0.0, top=max_energy_ev)

    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label(cbar_label)

    fig.savefig(output_pdf, format="pdf")
    plt.close(fig)


def export_spectrum_txt(
    txt_path: str,
    energy_ev: np.ndarray,
    magnitude: np.ndarray,
    phase: np.ndarray,
    col_num: int,
    deriv_order: int,
    window_name: str,
    pad_factor: float,
    unwrap_phase: bool,
) -> None:
    """Export energy (eV), magnitude, and phase arrays to a whitespace-delimited text file."""
    phase_col_desc = "unwrapped_phase_rad" if unwrap_phase else "phase_rad"
    header = (
        f"col={col_num} deriv={deriv_order} window={window_name} "
        f"pad_factor={pad_factor} unwrap_phase={unwrap_phase}\n"
        f"energy_ev magnitude {phase_col_desc}"
    )
    out_table = np.column_stack([energy_ev, magnitude, phase])
    np.savetxt(txt_path, out_table, fmt="%.18e", header=header)


def plot_ft_to_pdf(
    energy_ev: np.ndarray,
    magnitude: np.ndarray,
    phase: np.ndarray,
    max_energy_ev: float,
    output_pdf: str,
    col_num: int = 4,
    linear_mag: bool = False,
    deriv_order: int = 0,
    unwrap_phase: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plot magnitude and phase vs. photon energy (eV), export to PDF, and return sliced arrays."""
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
        f"Magnitude $|\\tilde{{y}}_{{{col_num}}}(E)|$"
        if deriv_order == 0
        else f"Magnitude Col {col_num} (deriv n={deriv_order})"
    )
    title_text = (
        f"Fourier Transform of Column {col_num}"
        if deriv_order == 0
        else f"Fourier Transform of Column {col_num} (Derivative Order n={deriv_order})"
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
    return e_sub, mag_sub, phase_sub


def main():
    parser = argparse.ArgumentParser(
        description="Plot FT and/or 2D Gabor transform of a selected column vs. energy in eV."
    )
    parser.add_argument("input_file", help="Path to temporal .txt file")
    parser.add_argument(
        "--column",
        type=int,
        default=4,
        help="1-based column index to transform (default: 4)",
    )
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
        help="Window function for 1D FT before zero-padding (default: none)",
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
        help="Append round(N * pad_factor) trailing zeros before the FT (default: 0.0)",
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
        help="Plot magnitude on a linear scale instead of the default log scale",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="ft_spectrum.pdf",
        help="Output PDF filename for 1D FT (default: ft_spectrum.pdf)",
    )
    parser.add_argument(
        "--save-txt",
        default=None,
        help="Optional path to export 1D FT energy (eV), magnitude, and phase as text",
    )
    parser.add_argument(
        "--save-full-grid",
        action="store_true",
        help="With --save-txt, export full rfft grid up to Nyquist instead of clipping at --max-ev",
    )
    parser.add_argument(
        "--gabor",
        action="store_true",
        help="Compute and plot the 2D Gabor transform to PDF",
    )
    parser.add_argument(
        "--gabor-width",
        type=float,
        default=None,
        help="Gaussian window width (sigma) in --gabor-width-unit (default: 10 * dt)",
    )
    parser.add_argument(
        "--gabor-width-unit",
        default=None,
        help="Unit of --gabor-width: fs, as, ps, s, or au (default: same as --time-unit)",
    )
    parser.add_argument(
        "--gabor-stride",
        type=int,
        default=1,
        help="Step size in input time samples between Gaussian window shifts (default: 1)",
    )
    parser.add_argument(
        "--gabor-output",
        default="gabor_spectrum.pdf",
        help="Output PDF filename for 2D Gabor transform (default: gabor_spectrum.pdf)",
    )
    args = parser.parse_args()

    data = np.loadtxt(args.input_file)
    if data.ndim != 2 or data.shape[1] < 1:
        raise ValueError(
            f"Expected a 2D table with at least 1 column in '{args.input_file}', "
            f"got shape {data.shape}."
        )
    if args.column < 1 or args.column > data.shape[1]:
        raise ValueError(
            f"--column {args.column} is out of range for '{args.input_file}' "
            f"(file has {data.shape[1]} columns; use 1..{data.shape[1]})."
        )

    col_idx = args.column - 1
    signal = data[:, col_idx]
    dt_sec = time_step_to_seconds(args.dt, args.time_unit)

    if args.gabor:
        width_unit = args.gabor_width_unit if args.gabor_width_unit is not None else args.time_unit
        sigma_sec = (
            time_step_to_seconds(args.gabor_width, width_unit)
            if args.gabor_width is not None
            else 10.0 * dt_sec
        )
        shifts_sec, g_energy_ev, g_de_ev, gabor_mag, _ = compute_gabor_transform(
            signal=signal,
            dt_sec=dt_sec,
            sigma_sec=sigma_sec,
            pad_factor=args.pad_factor,
            deriv_order=args.deriv,
            no_phase_shift=args.no_phase_shift,
            unwrap_phase=args.unwrap_phase,
            shift_step_samples=args.gabor_stride,
        )
        print(f"Gabor shifts:      {shifts_sec.size} (stride: {args.gabor_stride} samples)")
        print(f"Gaussian width:    {sigma_sec:.6e} s")
        print(f"Gabor dE:          {g_de_ev:.6e} eV")
        print(f"Saving Gabor PDF:  {args.gabor_output}")
        plot_gabor_to_pdf(
            shifts_sec=shifts_sec,
            energy_ev=g_energy_ev,
            gabor_mag=gabor_mag,
            max_energy_ev=args.max_ev,
            output_pdf=args.gabor_output,
            col_num=args.column,
            linear_mag=args.linear_mag,
            deriv_order=args.deriv,
        )
        return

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
    print(f"Selected column:   {args.column} (of {data.shape[1]})")
    print(f"Window function:   {args.window}")
    print(f"Trailing zeros:    {n_pad} (factor: {args.pad_factor})")
    print(f"Total FFT length:  {n_fft}")
    print(f"Derivative order:  {args.deriv}")
    print(f"Phase unwrapped:   {args.unwrap_phase}")
    print(f"Energy step (dE):  {de_ev:.6e} eV")
    print(f"Nyquist limit:     {nyquist_ev:.6e} eV")
    print(f"Magnitude scale:   {scale_mode}")
    print(f"Saving PDF to:     {args.output}")

    e_sub, mag_sub, phase_sub = plot_ft_to_pdf(
        energy_ev=energy_ev,
        magnitude=magnitude,
        phase=phase,
        max_energy_ev=args.max_ev,
        output_pdf=args.output,
        col_num=args.column,
        linear_mag=args.linear_mag,
        deriv_order=args.deriv,
        unwrap_phase=args.unwrap_phase,
    )

    if args.save_txt:
        if args.save_full_grid:
            e_out, mag_out, phase_out = energy_ev, magnitude, phase
        else:
            e_out, mag_out, phase_out = e_sub, mag_sub, phase_sub
        export_spectrum_txt(
            txt_path=args.save_txt,
            energy_ev=e_out,
            magnitude=mag_out,
            phase=phase_out,
            col_num=args.column,
            deriv_order=args.deriv,
            window_name=args.window,
            pad_factor=args.pad_factor,
            unwrap_phase=args.unwrap_phase,
        )
        print(f"Saving spectrum:   {args.save_txt} ({e_out.size} rows)")


if __name__ == "__main__":
    main()
