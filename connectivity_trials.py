"""
Python implementation of FieldTrip's ft_connectivity_wpli.m

This module implements the weighted phase lag index (wPLI) connectivity measure
as described in:
Vinck M, Oostenveld R, van Wingerden M, Battaglia F, Pennartz CM.
An improved index of phase-synchronization for electrophysiological data
in the presence of volume-conduction, noise and sample-size bias.
NeuroImage. 2011 Apr 15;55(4):1548-65.

Original MATLAB implementation:
https://github.com/fieldtrip/fieldtrip/blob/master/connectivity/ft_connectivity_wpli.m

Key difference from connectivity.py:
- This implementation averages across TRIALS/REPETITIONS (first dimension)
- connectivity.py averages across TIME (last dimension)
"""

import numpy as np
import warnings
from typing import Optional, Tuple, Union


def ft_connectivity_wpli(
    inputdata: np.ndarray,
    debias: bool = False,
    dojack: bool = False,
    isunivariate: bool = False,
    cumtapcnt: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, Optional[np.ndarray], Union[np.ndarray, int]]:
    """
    Compute weighted phase lag index from cross-spectral density matrix.

    This implements the wPLI connectivity measure by averaging across trials/repetitions,
    following the approach in Vinck et al. (2011).

    Parameters
    ----------
    inputdata : np.ndarray
        Input data organized in one of two formats:

        Format 1 (isunivariate=False, default):
            Pre-computed cross-spectral densities with shape:
            (n_repetitions, n_channels, n_channels) or
            (n_repetitions, n_channels, n_channels, n_freqs) or
            (n_repetitions, n_channels, n_channels, n_freqs, n_times)

        Format 2 (isunivariate=True):
            Fourier coefficients with shape:
            (n_repetitions_tapers, n_channels) or
            (n_repetitions_tapers, n_channels, n_freqs) or
            (n_repetitions_tapers, n_channels, n_freqs, n_times)

        IMPORTANT: First dimension should contain repetitions/trials.
        Do NOT input pre-averaged data or leave-one-out averages.

    debias : bool, optional
        If True, compute debiased wPLI (Vinck et al. 2011, Eq. 8).
        Default: False

    dojack : bool, optional
        If True, compute jackknife variance estimate using leave-one-out.
        Only supported when isunivariate=False.
        Default: False

    isunivariate : bool, optional
        If True, compute CSD on-the-fly from Fourier coefficients (saves memory).
        If False, expects pre-computed CSD.
        Default: False

    cumtapcnt : np.ndarray, optional
        Vector containing cumulative taper counts, defining how tapers should
        be combined into repetitions. Only used when isunivariate=True.
        If None, assumes each slice is a repetition (ones array).

    Returns
    -------
    wpli : np.ndarray
        Weighted phase lag index with shape matching input dimensions minus
        the first (repetitions) dimension.
        Shape: (n_channels, n_channels, ...) for remaining dimensions

    v : np.ndarray or None
        Jackknife variance estimate (only if dojack=True and n_trials > 2).
        Same shape as wpli. None if dojack=False or insufficient trials.

    n : int or np.ndarray
        Number of repetitions/trials used in computation.
        If NaN handling is used, returns array showing count per element.

    Examples
    --------
    >>> # Standard wPLI from CSD
    >>> csd = np.random.randn(100, 10, 10) + 1j * np.random.randn(100, 10, 10)
    >>> wpli, _, n = ft_connectivity_wpli(csd)
    >>> wpli.shape
    (10, 10)

    >>> # Debiased wPLI with variance estimate
    >>> wpli, variance, n = ft_connectivity_wpli(csd, debias=True, dojack=True)

    >>> # From Fourier coefficients (on-the-fly CSD)
    >>> fourier = np.random.randn(500, 10) + 1j * np.random.randn(500, 10)
    >>> cumtapcnt = np.ones(100) * 5  # 100 trials, 5 tapers each
    >>> wpli, _, n = ft_connectivity_wpli(fourier, isunivariate=True, cumtapcnt=cumtapcnt)

    Notes
    -----
    Mathematical formulation:

    Standard wPLI:
        wPLI = E[Im(CSD)] / E[|Im(CSD)|]

    Debiased wPLI:
        wPLI = (E[Im(CSD)]² - E[Im(CSD)²]) / (E[|Im(CSD)|]² - E[Im(CSD)²])

    where E[·] denotes expectation (average) across trials/repetitions.

    References
    ----------
    Vinck M, Oostenveld R, van Wingerden M, Battaglia F, Pennartz CM (2011).
    An improved index of phase-synchronization for electrophysiological data
    in the presence of volume-conduction, noise and sample-size bias.
    NeuroImage 55(4):1548-65.
    """

    # Input validation
    if dojack and isunivariate:
        raise ValueError(
            'Jackknife variance estimation with on-the-fly CSD computation '
            'is not supported'
        )

    if isunivariate:
        return _wpli_univariate(inputdata, debias, cumtapcnt)
    else:
        return _wpli_bivariate(inputdata, debias, dojack)


def _wpli_univariate(
    inputdata: np.ndarray,
    debias: bool,
    cumtapcnt: Optional[np.ndarray]
) -> Tuple[np.ndarray, None, int]:
    """
    Compute wPLI on-the-fly from Fourier coefficients.

    This mode saves memory when dealing with many trials by computing
    CSD trial-by-trial instead of storing all CSDs in memory.
    """

    # Setup cumtapcnt (how many tapers per trial)
    if cumtapcnt is None:
        cumtapcnt = np.ones(inputdata.shape[0], dtype=int)

    assert np.sum(cumtapcnt) == inputdata.shape[0], \
        "Sum of cumtapcnt must equal number of tapers in inputdata"

    # Get dimensions
    siz = list(inputdata.shape) + [1]  # Pad for consistency
    n_chan = siz[1]
    outsiz = [n_chan, n_chan] + siz[2:]
    n_trials = len(cumtapcnt)

    # Cumulative sum for indexing
    sumtapcnt = np.concatenate([[0], np.cumsum(cumtapcnt)])

    # Initialize accumulators
    outsum = np.zeros(outsiz, dtype=np.complex128)
    outsumW = np.zeros(outsiz, dtype=np.complex128)
    outssq = np.zeros(outsiz, dtype=np.complex128)

    # Loop over trials
    for k in range(n_trials):
        # Get indices for this trial's tapers
        indx = slice(sumtapcnt[k], sumtapcnt[k + 1])

        # Process each frequency/time point
        for m in range(np.prod(outsiz[2:])):
            # Get trial data (transpose to have channels as rows)
            trial = inputdata[indx, :, m].T  # Shape: (n_chan, n_tapers)

            # Compute CSD imaginary part
            # trial @ trial.conj().T gives CSD for all channel pairs
            csd = trial @ trial.conj().T
            csd_imag = np.imag(csd) / cumtapcnt[k]

            # Accumulate
            flat_idx = np.unravel_index(m, outsiz[2:])
            idx = (slice(None), slice(None)) + flat_idx
            outsum[idx] += csd_imag
            outsumW[idx] += np.abs(csd_imag)
            outssq[idx] += csd_imag**2

    # Compute wPLI
    if debias:
        wpli = (outsum**2 - outssq) / (outsumW**2 - outssq)
    else:
        wpli = outsum / outsumW

    # Return real part (small imaginary parts may arise from numerical errors)
    return np.real(wpli), None, n_trials


def _wpli_bivariate(
    inputdata: np.ndarray,
    debias: bool,
    dojack: bool
) -> Tuple[np.ndarray, Optional[np.ndarray], Union[int, np.ndarray]]:
    """
    Compute wPLI from pre-computed CSD.

    This is the standard mode that operates on cross-spectral densities.
    """

    siz = list(inputdata.shape) + [1]  # Pad for consistency
    n = siz[0]  # Number of repetitions/trials

    # Handle single trial case
    if n <= 1:
        warnings.warn(
            'Computation of wPLI requires >1 trial, returning NaNs',
            UserWarning
        )
        wpli = np.full(siz[1:], np.nan)
        v = None
        return wpli, v, n

    # Take imaginary part of CSD
    inputdata = np.imag(inputdata)

    # Compute sums across trials (axis 0)
    outsum = np.nansum(inputdata, axis=0)  # Shape: (n_channels, n_channels, ...)
    outsumW = np.nansum(np.abs(inputdata), axis=0)

    # Compute wPLI
    if debias:
        outssq = np.nansum(inputdata**2, axis=0)
        wpli = (outsum**2 - outssq) / (outsumW**2 - outssq)
    else:
        wpli = outsum / outsumW

    # Reshape to remove singleton dimensions
    wpli = wpli.reshape(siz[1:]).squeeze()

    # Jackknife variance estimation
    v = None
    n_out = n

    if dojack and n > 2:
        leave1outsum = np.zeros([1] + siz[1:])
        leave1outssq = np.zeros([1] + siz[1:])

        # Leave-one-out loop
        for k in range(n):
            # Compute wPLI without k-th trial
            s = outsum - inputdata[k, ...]
            sw = outsumW - np.abs(inputdata[k, ...])

            if debias:
                sq = outssq - inputdata[k, ...]**2
                num = s**2 - sq
                denom = sw**2 - sq
            else:
                num = s
                denom = sw

            # Compute leave-one-out estimate
            tmp = num / denom
            tmp = np.nan_to_num(tmp, nan=0.0)  # Handle NaNs

            leave1outsum += tmp
            leave1outssq += tmp**2

        # Compute variance using Efron's formula (Eq. 11.5)
        # Handle NaN counts
        n_valid = np.sum(~np.isnan(inputdata), axis=0)
        n_valid = n_valid.reshape([1] + siz[1:])

        # Variance: (n-1)^2 * (E[θ_i^2] - E[θ_i]^2/n) / (n-1)
        v = ((n_valid - 1)**2 *
             (leave1outssq - leave1outsum**2 / n_valid) /
             (n_valid - 1))

        v = v.reshape(siz[1:]).squeeze()
        n_out = n_valid.reshape(siz[1:]).squeeze()

    elif dojack and n <= 2:
        warnings.warn(
            'Jackknife variance requires >2 trials, returning NaNs',
            UserWarning
        )
        v = np.full(siz[1:], np.nan).squeeze()

    return wpli, v, n_out


def wpli_from_epochs(
    epochs_data: np.ndarray,
    sfreq: float,
    fmin: float,
    fmax: float,
    debias: bool = False,
    dojack: bool = False
) -> Tuple[np.ndarray, Optional[np.ndarray], Union[int, np.ndarray]]:
    """
    Convenience function to compute wPLI from epoched time-series data.

    This function handles the full pipeline:
    1. Bandpass filter each epoch
    2. Compute analytic signal (Hilbert transform)
    3. Compute cross-spectral density
    4. Compute wPLI

    Parameters
    ----------
    epochs_data : np.ndarray
        Epoched data with shape (n_epochs, n_channels, n_times)

    sfreq : float
        Sampling frequency in Hz

    fmin : float
        Lower frequency bound for bandpass filter (Hz)

    fmax : float
        Upper frequency bound for bandpass filter (Hz)

    debias : bool, optional
        If True, compute debiased wPLI. Default: False

    dojack : bool, optional
        If True, compute jackknife variance. Default: False

    Returns
    -------
    wpli : np.ndarray
        Weighted phase lag index, shape (n_channels, n_channels)

    v : np.ndarray or None
        Jackknife variance estimate (if dojack=True)

    n : int
        Number of epochs used

    Example
    -------
    >>> # Generate example data
    >>> n_epochs, n_channels, n_times = 100, 10, 1000
    >>> sfreq = 250.0  # Hz
    >>> data = np.random.randn(n_epochs, n_channels, n_times)
    >>> wpli, var, n = wpli_from_epochs(data, sfreq, 8, 13)  # Alpha band
    >>> print(f"wPLI shape: {wpli.shape}, computed from {n} epochs")
    """
    from scipy.signal import hilbert, butter, filtfilt

    n_epochs, n_channels, n_times = epochs_data.shape

    # Bandpass filter
    nyq = sfreq / 2.0
    low = fmin / nyq
    high = fmax / nyq
    b, a = butter(4, [low, high], btype='band')

    filtered_data = np.zeros_like(epochs_data)
    for epoch_idx in range(n_epochs):
        for chan_idx in range(n_channels):
            filtered_data[epoch_idx, chan_idx, :] = filtfilt(
                b, a, epochs_data[epoch_idx, chan_idx, :]
            )

    # Compute analytic signal (Hilbert transform)
    analytic_signal = hilbert(filtered_data, axis=-1)

    # Compute CSD for each epoch (across all time points)
    # Shape: (n_epochs, n_channels, n_channels, n_times)
    csd = np.zeros((n_epochs, n_channels, n_channels, n_times),
                   dtype=np.complex128)

    for epoch_idx in range(n_epochs):
        for i in range(n_channels):
            for j in range(n_channels):
                csd[epoch_idx, i, j, :] = (
                    analytic_signal[epoch_idx, i, :] *
                    np.conj(analytic_signal[epoch_idx, j, :])
                )

    # Average CSD across time to get one CSD per epoch
    # Shape: (n_epochs, n_channels, n_channels)
    csd_averaged = np.mean(csd, axis=-1)

    # Compute wPLI across epochs
    wpli, v, n = ft_connectivity_wpli(csd_averaged, debias=debias, dojack=dojack)

    return wpli, v, n


if __name__ == "__main__":
    """
    Example usage and validation
    """
    print("Testing ft_connectivity_wpli implementation\n")
    print("=" * 60)

    # Example 1: Basic wPLI from CSD
    print("\nExample 1: Basic wPLI from CSD")
    print("-" * 60)
    n_trials, n_channels = 100, 5
    csd = np.random.randn(n_trials, n_channels, n_channels)
    csd = csd + 1j * np.random.randn(n_trials, n_channels, n_channels)

    wpli, v, n = ft_connectivity_wpli(csd)
    print(f"Input shape: {csd.shape}")
    print(f"wPLI shape: {wpli.shape}")
    print(f"Number of trials: {n}")
    print(f"wPLI range: [{np.min(wpli):.4f}, {np.max(wpli):.4f}]")

    # Example 2: Debiased wPLI with jackknife variance
    print("\n\nExample 2: Debiased wPLI with jackknife variance")
    print("-" * 60)
    wpli_db, variance, n = ft_connectivity_wpli(csd, debias=True, dojack=True)
    print(f"Debiased wPLI range: [{np.min(wpli_db):.4f}, {np.max(wpli_db):.4f}]")
    print(f"Variance shape: {variance.shape}")
    print(f"Standard error range: [{np.min(np.sqrt(variance)):.4f}, {np.max(np.sqrt(variance)):.4f}]")

    # Example 3: On-the-fly CSD from Fourier coefficients
    print("\n\nExample 3: On-the-fly CSD from Fourier coefficients")
    print("-" * 60)
    n_trials, n_tapers_per_trial = 50, 3
    n_total_tapers = n_trials * n_tapers_per_trial
    fourier_data = np.random.randn(n_total_tapers, n_channels)
    fourier_data = fourier_data + 1j * np.random.randn(n_total_tapers, n_channels)
    cumtapcnt = np.ones(n_trials, dtype=int) * n_tapers_per_trial

    wpli_univ, _, n = ft_connectivity_wpli(
        fourier_data,
        isunivariate=True,
        cumtapcnt=cumtapcnt,
        debias=True
    )
    print(f"Fourier input shape: {fourier_data.shape}")
    print(f"Cumtapcnt: {n_tapers_per_trial} tapers × {n_trials} trials")
    print(f"wPLI shape: {wpli_univ.shape}")
    print(f"wPLI range: [{np.min(wpli_univ):.4f}, {np.max(wpli_univ):.4f}]")

    # Example 4: Multi-dimensional (with frequency dimension)
    print("\n\nExample 4: Multi-dimensional CSD (with frequency)")
    print("-" * 60)
    n_freqs = 10
    csd_freq = np.random.randn(n_trials, n_channels, n_channels, n_freqs)
    csd_freq = csd_freq + 1j * np.random.randn(n_trials, n_channels, n_channels, n_freqs)

    wpli_freq, _, n = ft_connectivity_wpli(csd_freq, debias=True)
    print(f"Input shape: {csd_freq.shape}")
    print(f"wPLI shape: {wpli_freq.shape}")
    print(f"wPLI computed for {n_freqs} frequency bins")

    print("\n" + "=" * 60)
    print("All examples completed successfully!")
