"""
Unified Benchmarking Suite for Classical RF and Quantum U-FSO Communication Systems

This module provides comprehensive performance evaluation and visualization for two
distinct communication architectures:
  - Classical RF Channel: 60 GHz wireless transmission with thermal noise and interference
  - Quantum U-FSO Channel: Ultra-long free-space optics with atmospheric effects and security

The suite includes BER curves, constellation diagrams, security analysis, and channel
characterization benchmarks for portfolio demonstration and research validation.

Author: Portfolio Project
License: MIT
"""

# =============================================================================
# STANDARD LIBRARY AND THIRD-PARTY IMPORTS
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from typing import Dict, List, Tuple, Optional

# =============================================================================
# LOCAL MODULE IMPORTS
# =============================================================================

from modules.classical_rf.classical_setup import ClassicalSetup
from modules.classical_rf.classical_simulator import run_realistic_simulation
from modules.quantum_dvsdqc.quantum_simulator import QuantumSimulator



# =============================================================================
# MATPLOTLIB CONFIGURATION - IEEE SCIENTIFIC STANDARD
# =============================================================================

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'axes.linewidth': 1.2,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'legend.frameon': False,
    'lines.linewidth': 1.5,
    'lines.markersize': 7,
    'figure.autolayout': True
})


# =============================================================================
# SECTION 1: CLASSICAL RF BENCHMARKS
# =============================================================================

# Configuration constants for Classical RF channel
CLASSICAL_BASE_CONFIG = {
    'ENABLE_FSPL': True,
    'ENABLE_OXYGEN': True,
    'ENABLE_OCCLUSION': False,
    'ENABLE_THERMAL_NOISE': True,
    'ENABLE_PHASE_NOISE': True,
    'ENABLE_WIGIG': False,
    'ENABLE_HAMMING': False,
    'DISTANCE_M': 450.0,
    'OXYGEN_ATTENUATION_DB_KM': 14.0,
    'TEMPERATURE_K': 300.0,
    'THERMAL_NOISE_FIGURE_DB': 28.0,
    'PHASE_NOISE_STD_DEG': 1.5,
    'SOURCE_POWER_DBM': 0.0,
    'TX_GAIN_DB': 10.0,
    'TX_ANTENNA_DBI': 38.0,
    'RX_ANTENNA_DBI': 38.0,
    'OCCLUSION_DURATION_MS': 5000,
    'OCCLUSION_ATTENUATION_DB': 40.0,
    'OCCLUSION_START_TIME_MS': None,
    'WIGIG_DURATION_MS': 0.1,
    'WIGIG_SIR_DB': 10,
    'WIGIG_START_TIME_MS': None,
    'FSPL_VARIANCE_DB': 0.5,
}


def benchmark_classical_ber_vs_snr(
    bitstream_size: int = 100000,
    snr_range: np.ndarray = None,
    enable_hamming_values: List[bool] = None,
    num_trials: int = 2,
    verbose: bool = False
) -> Dict:
    """
    Classical RF benchmark: BER vs SNR characterization.
    
    Measures bit error rate across a range of signal-to-noise ratios using
    thermal noise modulation via noise figure adjustment.
    
    Args:
        bitstream_size: Number of bits per trial
        snr_range: Array of SNR values in dB to evaluate
        enable_hamming_values: List of Hamming code enable/disable configurations
        num_trials: Number of independent trials per point
        verbose: Enable detailed console output
        
    Returns:
        Dictionary mapping configuration labels to {snr_values, ber_values}
    """
    if snr_range is None:
        snr_range = np.linspace(2, 22, 11)
    if enable_hamming_values is None:
        enable_hamming_values = [True, False]
    
    results = {}
    setup = ClassicalSetup(fspl_variance_db=CLASSICAL_BASE_CONFIG['FSPL_VARIANCE_DB'])
    
    print("=" * 80)
    print("BENCHMARK: BER vs SNR (Classical RF Channel)")
    print("=" * 80)
    
    BER_FLOOR = 1 / (bitstream_size * num_trials * 10)
    SNR_BASE_ESTIMADO = 50.23
    
    for enable_hamming in enable_hamming_values:
        label = f"Hamming: {'ON' if enable_hamming else 'OFF'}"
        print(f"\n[{label}]")
        
        ber_values = []
        snr_achieved = []
        
        for snr_target in snr_range:
            thermal_noise_figure_db = SNR_BASE_ESTIMADO - snr_target
            
            config = CLASSICAL_BASE_CONFIG.copy()
            config['ENABLE_HAMMING'] = enable_hamming
            config['THERMAL_NOISE_FIGURE_DB'] = thermal_noise_figure_db
            
            ber_trial = []
            snr_trial = []
            
            for trial in range(num_trials):
                bitstream_original = np.random.randint(0, 2, size=bitstream_size, dtype=np.uint8)
                _, metrics = run_realistic_simulation(
                    setup, 
                    bitstream_original, 
                    config=config,
                    verbose=verbose
                )
                
                ber_trial.append(metrics['ber'])
                snr_trial.append(metrics['snr_db'])
            
            ber_mean = np.mean(ber_trial)
            snr_mean = np.mean(snr_trial)
            plot_ber = ber_mean if ber_mean > 0 else BER_FLOOR
            
            ber_values.append(plot_ber)
            snr_achieved.append(snr_mean)
            
            print(f"  SNR Target: {snr_target:5.1f} dB → SNR Achieved: {snr_mean:6.2f} dB | "
                  f"BER: {ber_mean:.6e}")
        
        results[label] = {
            'snr_values': snr_achieved,
            'ber_values': ber_values,
        }
    
    return results


def benchmark_classical_ber_vs_occlusion(
    setup: ClassicalSetup,
    bitstream_size: int = 200000,
    atten_range: np.ndarray = None,
    num_trials: int = 3,
    verbose: bool = False
) -> Dict:
    """
    Classical RF benchmark: Impact of occlusion attenuation on BER.
    
    Evaluates performance degradation when total blockage occurs,
    modeling obstacles between transmitter and receiver.
    
    Args:
        setup: ClassicalSetup instance
        bitstream_size: Number of bits per trial
        atten_range: Array of attenuation values in dB
        num_trials: Number of independent trials per point
        verbose: Enable detailed console output
        
    Returns:
        Dictionary with attenuation and BER values
    """
    if atten_range is None:
        atten_range = np.linspace(0.0, 80.0, 17)
    
    print("\n" + "=" * 80)
    print("BENCHMARK: BER vs Occlusion Attenuation")
    print("=" * 80)
    
    results = {}
    BER_FLOOR = 1e-6
    
    config = CLASSICAL_BASE_CONFIG.copy()
    hamming_status = "ON" if config.get('ENABLE_HAMMING', False) else "OFF"
    label = f"Current Config (Hamming {hamming_status})"
    print(f"\n[{label}]")
    
    ber_values = []
    
    for atten in atten_range:
        config['ENABLE_OCCLUSION'] = True
        config['OCCLUSION_ATTENUATION_DB'] = atten
        config['OCCLUSION_DURATION_MS'] = 1000.0
        config['OCCLUSION_START_TIME_MS'] = 0.0
        
        ber_trial = []
        for trial in range(num_trials):
            bitstream_original = np.random.randint(0, 2, size=bitstream_size, dtype=np.uint8)
            _, metrics = run_realistic_simulation(
                setup, 
                bitstream_original, 
                config=config,
                verbose=False
            )
            ber_trial.append(metrics['ber'])
        
        ber_mean = np.mean(ber_trial)
        plot_ber = max(ber_mean, BER_FLOOR)
        ber_values.append(plot_ber)
        
        print(f"  Attenuation: {atten:4.1f} dB → BER: {ber_mean:.6e}")
        
    results[label] = {
        'atten_values': atten_range,
        'ber_values': ber_values
    }
        
    return results


def benchmark_classical_iq_constellation(
    setup: ClassicalSetup,
    config: Dict,
    bitstream_size: int = 300000,
    verbose: bool = False
) -> Tuple:
    """
    Classical RF benchmark: I/Q constellation diagram for EVM visualization.
    
    Captures received symbols for visual assessment of modulation quality
    and noise characteristics under channel conditions.
    
    Args:
        setup: ClassicalSetup instance
        config: Configuration dictionary for simulation
        bitstream_size: Number of bits for simulation
        verbose: Enable detailed console output
        
    Returns:
        Tuple of (ideal_constellation, rx_symbols, actual_snr, ber)
    """
    print("=" * 80)
    print("BENCHMARK: I/Q Constellation Diagram")
    print("=" * 80)
    
    bitstream_original = np.random.randint(0, 2, size=bitstream_size, dtype=np.uint8)
    
    _, metrics = run_realistic_simulation(
        setup, 
        bitstream_original, 
        config=config,
        verbose=verbose
    )
    
    rx_symbols = metrics['symbols_rx_amp']
    ideal_constellation = setup.get_constellation()
    actual_snr = metrics['snr_db']
    ber = metrics['ber']
    
    print(f"  ✓ Simulation completed.")
    print(f"  ✓ Resulting SNR: {actual_snr:.2f} dB")
    print(f"  ✓ Resulting BER: {ber:.6e}")
    
    return ideal_constellation, rx_symbols, actual_snr, ber


def benchmark_classical_wigig_heatmap(
    setup: ClassicalSetup,
    bitstream_size: int = 5000000,
    sir_range: np.ndarray = None,
    interference_percent_range: np.ndarray = None,
    num_trials: int = 2,
    verbose: bool = False
) -> Dict:
    """
    Classical RF benchmark: Wi-Gig interference heatmap.
    
    Generates 2D performance map showing BER variation across different
    signal-to-interference ratios and interference duration percentages.
    
    Args:
        setup: ClassicalSetup instance
        bitstream_size: Number of bits per trial
        sir_range: Array of SIR values in dB
        interference_percent_range: Percentage of bits affected by interference
        num_trials: Number of trials per point
        verbose: Enable detailed console output
        
    Returns:
        Dictionary with heatmap data and parameters
    """
    if sir_range is None:
        sir_range = np.linspace(-10.0, 10.0, 12)
    if interference_percent_range is None:
        interference_percent_range = np.linspace(0.0, 100.0, 11)
    
    print("\n" + "=" * 80)
    print("BENCHMARK: Wi-Gig Interference Heatmap (SIR vs Duration)")
    print("=" * 80)
    
    transmission_time_s = bitstream_size * (7/4) / setup.BITRATE
    
    if verbose:
        print(f"  Bitstream: {bitstream_size:,} bits")
        print(f"  Bitrate: {setup.BITRATE/1e9:.1f} Gbps")
        print(f"  Total transmission time: {transmission_time_s*1e3:.3f} ms")
    
    ber_matrix = np.zeros((len(interference_percent_range), len(sir_range)))
    
    base_config = CLASSICAL_BASE_CONFIG.copy()
    base_config['ENABLE_WIGIG'] = True
    base_config['ENABLE_OCCLUSION'] = False
    
    print(f"\n  Sweeping {len(sir_range)} SIR values × {len(interference_percent_range)} interference percentages...")
    
    for j, sir in enumerate(sir_range):
        for i, interference_percent in enumerate(interference_percent_range):
            if interference_percent == 0.0:
                interference_duration_ms = 0.0
            else:
                interference_duration_ms = (interference_percent / 100.0) * (transmission_time_s * 1000.0)
            
            config = base_config.copy()
            config['WIGIG_SIR_DB'] = sir
            config['WIGIG_DURATION_MS'] = interference_duration_ms
            
            ber_trial = []
            for trial in range(num_trials):
                bitstream_original = np.random.randint(0, 2, size=bitstream_size, dtype=np.uint8)
                _, metrics = run_realistic_simulation(
                    setup, 
                    bitstream_original, 
                    config=config,
                    verbose=False
                )
                ber_trial.append(metrics['ber'])
            
            ber_matrix[i, j] = np.mean(ber_trial)
            
            if verbose and (j == 0 or j == len(sir_range) - 1):
                print(f"    Interf. {interference_percent:5.1f}% @ SIR {sir:6.1f} dB → "
                      f"BER: {ber_matrix[i, j]:.2e}")
    
    return {
        'sir_values': sir_range,
        'interference_percent_values': interference_percent_range,
        'ber_matrix': ber_matrix,
        'transmission_time_ms': transmission_time_s * 1000.0
    }


# =============================================================================
# SECTION 2: QUANTUM U-FSO BENCHMARKS
# =============================================================================

# Configuration constants for Quantum U-FSO channel
QUANTUM_SETUP_CONFIG = {
    'repetition_factor': 200,
    'mu_signal': 0.8,
    'mu_decoy': 0.1,
    'ratio_signal_pulses': 0.8,
    'detector_efficiency': 0.4,
    'dark_count_prob': 1e-6,
    'seed': 123456
}

QUANTUM_CHANNEL_CONFIG = {
    'distance': 450.0,
    'wavelength': 850e-9,
    'transmit_aperture': 0.1,
    'receiver_aperture': 0.1,
    'coupling_loss_db': 3.0,
    'alpha_att': 1.5,
    'sigma_i_2': 0.2,
    'pulse_rate_hz': 100e6,
    'flip_prob': 0.02,
    'occlusion_duration_s': 0.5,
    'occlusions_per_second': 0.05,
    'eve_interception_fraction': 0.5
}

QUANTUM_TOGGLES = {
    'geometric_loss': True,
    'atmospheric_loss': True,
    'scintillation': True,
    'decoherence': True,
    'occlusion': False,
    'eve_attack': False,
    'use_fec': True,
    'eve_beam_split': False
}


def benchmark_quantum_video_viability(
    bitstream_size: int = 50000,
    alpha_range: np.ndarray = None,
    redundancies: List[int] = None,
    num_trials: int = 3,
    verbose: bool = False
) -> Dict:
    """
    Quantum U-FSO benchmark: Video transmission viability analysis.
    
    Evaluates reconstructed BER across atmospheric attenuation coefficients
    and redundancy levels for different environmental conditions.
    
    Args:
        bitstream_size: Number of bits per trial
        alpha_range: Atmospheric attenuation coefficients (km^-1)
        redundancies: List of redundancy factor values
        num_trials: Number of independent trials per point
        verbose: Enable detailed console output
        
    Returns:
        Dictionary mapping redundancy labels to alpha and error data
    """
    if alpha_range is None:
        alpha_range = np.linspace(0.1, 10.0, 15)
    if redundancies is None:
        redundancies = [50, 100, 150, 200, 250]
    
    results = {}
    
    print("=" * 80)
    print("BENCHMARK: Quantum Video Transmission Viability (BER Reconstruction)")
    print("=" * 80)
    
    ERROR_FLOOR = 1 / (bitstream_size * num_trials * 10)
    
    for r in redundancies:
        label = f"N = {r}"
        print(f"\n[Evaluating Redundancy: {label}]")
        
        final_errors = []
        
        for alpha in alpha_range:
            setup_config = QUANTUM_SETUP_CONFIG.copy()
            channel_config = QUANTUM_CHANNEL_CONFIG.copy()
            
            setup_config['repetition_factor'] = r
            channel_config['alpha_att'] = alpha
            
            err_trial = []
            
            for trial in range(num_trials):
                sim = QuantumSimulator(
                    setup_params=setup_config, 
                    channel_params=channel_config, 
                    toggles=QUANTUM_TOGGLES
                )
                metrics = sim.run_simulation(num_bits=bitstream_size)
                err_trial.append(metrics['BER_final'])
            
            err_mean = np.mean(err_trial)
            plot_err = err_mean if err_mean > 0 else ERROR_FLOOR
            final_errors.append(plot_err)
            
            if verbose or alpha in [alpha_range[0], alpha_range[-1]]:
                print(f"  Alpha: {alpha:4.1f} km^-1 → Final BER: {err_mean:.6e}")
        
        results[label] = {
            'alpha_values': alpha_range,
            'final_error_values': final_errors
        }
    
    return results


def benchmark_quantum_transmittance_vs_smog(
    bitstream_size: int = 50000,
    alpha_range: np.ndarray = None,
    num_trials: int = 3,
    verbose: bool = False
) -> Dict:
    """
    Quantum U-FSO benchmark: Photon transmittance vs atmospheric pollution.
    
    Evaluates channel transmission rate and detection efficiency across
    different atmospheric attenuation conditions (fog, smog, haze).
    
    Args:
        bitstream_size: Number of bits per trial
        alpha_range: Atmospheric attenuation coefficients (km^-1)
        num_trials: Number of independent trials per point
        verbose: Enable detailed console output
        
    Returns:
        Dictionary with alpha, channel transmittance, and detection rate data
    """
    if alpha_range is None:
        alpha_range = np.linspace(0.1, 10.0, 20)
    
    print("\n" + "=" * 80)
    print("BENCHMARK: Photon Transmittance vs Atmospheric Attenuation")
    print("=" * 80)
    
    results = {
        'alpha_values': alpha_range,
        't_channel_mean': [],
        't_detection_mean': []
    }
    
    detector_efficiency = QUANTUM_SETUP_CONFIG['detector_efficiency']
    
    for alpha in alpha_range:
        setup_config = QUANTUM_SETUP_CONFIG.copy()
        channel_config = QUANTUM_CHANNEL_CONFIG.copy()
        
        channel_config['alpha_att'] = alpha
        
        t_chan_trial = []
        
        for trial in range(num_trials):
            sim = QuantumSimulator(
                setup_params=setup_config, 
                channel_params=channel_config, 
                toggles=QUANTUM_TOGGLES
            )
            
            metrics = sim.run_simulation(num_bits=bitstream_size)
            t_total = metrics['channel_stats']['mean_survival_prob']
            t_chan_trial.append(t_total)
            
        mean_t_chan = np.mean(t_chan_trial)
        mean_t_det = mean_t_chan * detector_efficiency
        
        results['t_channel_mean'].append(mean_t_chan)
        results['t_detection_mean'].append(mean_t_det)
        
        if verbose or alpha in [alpha_range[0], alpha_range[-1]]:
            print(f"  Alpha: {alpha:4.1f} km^-1 → T_Channel: {mean_t_chan:.2e} | "
                  f"T_Detection: {mean_t_det:.2e}")
            
    return results


def benchmark_quantum_eve_attack(
    bitstream_size: int = 50000,
    interception_range: np.ndarray = None,
    num_trials: int = 3,
    verbose: bool = False
) -> Dict:
    """
    Quantum U-FSO benchmark: Security analysis against eavesdropping.
    
    Evaluates detection of intercept-resend attacks by analyzing changes in
    sifted QBER and signal-to-decoy ratio with increasing eavesdropper presence.
    
    Args:
        bitstream_size: Number of bits per trial
        interception_range: Fraction of photons intercepted by Eve (0 to 1)
        num_trials: Number of independent trials per point
        verbose: Enable detailed console output
        
    Returns:
        Dictionary with interception fractions and security metrics
    """
    if interception_range is None:
        interception_range = np.linspace(0.0, 1.0, 11)
    
    print("\n" + "=" * 80)
    print("BENCHMARK: Intercept-Resend Attack Detection")
    print("=" * 80)
    
    results = {
        'interception_fractions': interception_range,
        'sifted_qber_mean': [],
        'actual_ratio_mean': [],
        'theo_ratio_mean': []
    }
    
    for frac in interception_range:
        setup_config = QUANTUM_SETUP_CONFIG.copy()
        channel_config = QUANTUM_CHANNEL_CONFIG.copy()
        toggles = QUANTUM_TOGGLES.copy()
        
        toggles['eve_attack'] = True
        channel_config['eve_interception_fraction'] = frac
        channel_config['alpha_att'] = 0.5
        
        trial_qber = []
        trial_actual_ratio = []
        trial_theo_ratio = []
        
        for trial in range(num_trials):
            sim = QuantumSimulator(
                setup_params=setup_config, 
                channel_params=channel_config, 
                toggles=toggles
            )
            
            metrics = sim.run_simulation(num_bits=bitstream_size)
            
            trial_qber.append(metrics['decoy_stats']['average_sifted_qber'])
            trial_actual_ratio.append(metrics['decoy_stats']['actual_ratio'])
            trial_theo_ratio.append(metrics['decoy_stats']['theo_ratio'])
            
        mean_qber = np.mean(trial_qber)
        mean_actual_ratio = np.mean(trial_actual_ratio)
        mean_theo_ratio = np.mean(trial_theo_ratio)
        
        results['sifted_qber_mean'].append(mean_qber)
        results['actual_ratio_mean'].append(mean_actual_ratio)
        results['theo_ratio_mean'].append(mean_theo_ratio)
        
        if verbose:
            print(f"  Eve Intercepts: {frac*100:5.1f}% → Sifted QBER: {mean_qber*100:5.2f}% | "
                  f"Ratio: {mean_actual_ratio:.4f}")
            
    return results


def benchmark_quantum_beam_splitter_attack(
    bitstream_size: int = 50000,
    interception_range: np.ndarray = None,
    test_alpha: float = QUANTUM_CHANNEL_CONFIG['alpha_att'],
    num_trials: int = 3,
    verbose: bool = False
) -> Dict:
    """
    Quantum U-FSO benchmark: Passive interception attack via beam splitter.
    
    Analyzes information leakage when Eve passively splits optical signal
    and estimates legitimate receiver's performance degradation detection.
    
    Args:
        bitstream_size: Number of bits per trial
        interception_range: Fraction of signal tapped by Eve
        test_alpha: Atmospheric attenuation coefficient (km^-1)
        num_trials: Number of independent trials per point
        verbose: Enable detailed console output
        
    Returns:
        Dictionary with BER comparison and dynamic threshold
    """
    if interception_range is None:
        interception_range = np.linspace(0.0, 0.9, 10)
    
    print("\n" + "=" * 80)
    print(f"BENCHMARK: Passive Beam Splitter Attack (Alpha = {test_alpha} km^-1)")
    print("=" * 80)
    
    # Dynamic threshold calculation
    sigma_i_2 = QUANTUM_CHANNEL_CONFIG['sigma_i_2']
    rel_scintillation = np.sqrt(np.exp(sigma_i_2) - 1)
    calculated_threshold = 3.0 + (rel_scintillation * 15.0) * np.exp(0.3 * test_alpha)
    calculated_threshold = min(calculated_threshold, 60.0)

    results = {
        'interception_fractions': interception_range,
        'bob_final_ber_mean': [],
        'eve_final_ber_mean': [],
        'dynamic_threshold': calculated_threshold,
        'alpha_used': test_alpha,
        'repetition_factor': QUANTUM_SETUP_CONFIG['repetition_factor']
    }
    
    for frac in interception_range:
        setup_config = QUANTUM_SETUP_CONFIG.copy()
        channel_config = QUANTUM_CHANNEL_CONFIG.copy()
        toggles = QUANTUM_TOGGLES.copy()
        
        toggles['eve_beam_split'] = True
        toggles['eve_attack'] = False
        channel_config['eve_interception_fraction'] = frac
        channel_config['alpha_att'] = test_alpha
        
        trial_bob_ber = []
        trial_eve_ber = []
        
        for trial in range(num_trials):
            sim = QuantumSimulator(
                setup_params=setup_config, 
                channel_params=channel_config, 
                toggles=toggles
            )
            
            metrics = sim.run_simulation(num_bits=bitstream_size)
            
            trial_bob_ber.append(metrics['BER_final'])
            trial_eve_ber.append(metrics['eve_ber'])
            
        mean_bob_ber = np.mean(trial_bob_ber)
        mean_eve_ber = np.mean(trial_eve_ber)
        
        results['bob_final_ber_mean'].append(mean_bob_ber)
        results['eve_final_ber_mean'].append(mean_eve_ber)
        
        if verbose:
            print(f"  Eve Taps: {frac*100:5.1f}% → Bob BER: {mean_bob_ber:.2e} | "
                  f"Eve BER: {mean_eve_ber:.2e}")
            
    print(f"\n[!] Dynamic Alert Threshold calculated: {calculated_threshold:.2f}% extraction.")
    return results


def benchmark_quantum_thermal_turbulence(
    bitstream_size: int = 50000,
    sigma_range: np.ndarray = None,
    num_trials: int = 3,
    verbose: bool = False
) -> Dict:
    """
    Quantum U-FSO benchmark: Thermal turbulence (asphalt effect) impact.
    
    Evaluates performance degradation caused by scintillation fading due to
    thermal gradients on urban streets (e.g., hot asphalt during summer).
    
    Args:
        bitstream_size: Number of bits per trial
        sigma_range: Scintillation variance values
        num_trials: Number of independent trials per point
        verbose: Enable detailed console output
        
    Returns:
        Dictionary with sigma, BER, and channel transmittance data
    """
    if sigma_range is None:
        sigma_range = np.linspace(0.01, 1.0, 15)
    
    print("\n" + "=" * 80)
    print("BENCHMARK: Thermal Turbulence Impact (Asphalt Effect)")
    print("=" * 80)
    
    results = {
        'sigma_values': sigma_range,
        'final_ber_mean': [],
        'channel_transmittance': []
    }
    
    ERROR_FLOOR = 1 / (bitstream_size * num_trials * 10)
    
    for sigma in sigma_range:
        setup_config = QUANTUM_SETUP_CONFIG.copy()
        channel_config = QUANTUM_CHANNEL_CONFIG.copy()
        
        channel_config['sigma_i_2'] = sigma
        
        ber_trial = []
        t_trial = []
        
        for trial in range(num_trials):
            sim = QuantumSimulator(
                setup_params=setup_config, 
                channel_params=channel_config, 
                toggles=QUANTUM_TOGGLES
            )
            metrics = sim.run_simulation(num_bits=bitstream_size)
            
            ber_trial.append(metrics['BER_final'])
            t_trial.append(metrics['channel_stats']['mean_survival_prob'])
            
        mean_ber = np.mean(ber_trial)
        results['final_ber_mean'].append(mean_ber if mean_ber > 0 else ERROR_FLOOR)
        results['channel_transmittance'].append(np.mean(t_trial))
        
        if verbose:
            print(f"  Scintillation Variance (σ_I²): {sigma:4.2f} → Final BER: {mean_ber:.2e}")
            
    return results


# =============================================================================
# SECTION 3: VISUALIZATION FUNCTIONS
# =============================================================================

def plot_classical_ber_vs_snr(
    results: Dict,
    title: str = "Classical RF: BER vs SNR",
    save_path: Optional[str] = None
) -> None:
    """Plot BER vs SNR curves for Classical RF channel with IEEE-compliant styling."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    colors = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']
    markers = ['o', 's', '^', 'D']
    
    for idx, (label, data) in enumerate(results.items()):
        ax.semilogy(
            data['snr_values'], 
            data['ber_values'], 
            linestyle='-',
            marker=markers[idx % len(markers)],
            linewidth=1.5,
            markersize=6,
            label=label,
            color=colors[idx % len(colors)],
            markeredgecolor='black',
            markeredgewidth=0.8,
            zorder=3
        )
    
    ax.set_xlabel('Signal-to-Noise Ratio (SNR) [dB]', fontweight='bold')
    ax.set_ylabel('Bit Error Rate (BER)', fontweight='bold')
    if title:
        ax.set_title(title, fontweight='bold', pad=15)
    
    ax.grid(True, which='major', color='#CCCCCC', linestyle='-', alpha=0.7, zorder=0)
    ax.grid(True, which='minor', color='#EEEEEE', linestyle=':', alpha=0.5, zorder=0)
    ax.tick_params(direction='in', which='both', right=True, top=True)
    
    ax.legend(loc='lower left', frameon=True, edgecolor='black', fancybox=False, framealpha=0.9)
    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        print(f"✓ Plot saved to: {save_path}")
    
    plt.show()


def plot_classical_ber_vs_occlusion(
    results: Dict,
    title: str = "Classical RF: BER vs Occlusion Attenuation",
    save_path: Optional[str] = None
) -> None:
    """Plot BER vs occlusion attenuation for Classical RF channel."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    colors = ['#000000', '#0072B2']
    
    for idx, (label, data) in enumerate(results.items()):
        ax.semilogy(
            data['atten_values'], 
            data['ber_values'], 
            color=colors[idx % len(colors)],
            marker='o',
            linestyle='-',
            linewidth=1.5, 
            markersize=6, 
            markeredgecolor='black', 
            markeredgewidth=0.8,
            label=label,
            zorder=3
        )
    
    ax.set_xlabel('Occlusion Attenuation [dB]', fontweight='bold')
    ax.set_ylabel('Bit Error Rate (BER)', fontweight='bold')
    
    if title:
        ax.set_title(title, fontweight='bold', pad=15)
    
    ax.grid(True, which='major', color='#CCCCCC', linestyle='-', alpha=0.7, zorder=0)
    ax.grid(True, which='minor', color='#EEEEEE', linestyle=':', alpha=0.5, zorder=0)
    ax.tick_params(direction='in', which='both', right=True, top=True)
    
    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        print(f"✓ Plot saved to: {save_path}")
    
    plt.show()


def plot_classical_iq_constellation(
    ideal_constellation: np.ndarray,
    rx_symbols: np.ndarray,
    snr_db: float,
    ber: float,
    title: Optional[str] = None,
    save_path: Optional[str] = None
) -> None:
    """Plot I/Q constellation diagram for Classical RF channel."""
    fig, ax = plt.subplots(figsize=(8, 8))
    
    if title is None:
        title = f"64-QAM Constellation Diagram\nSNR = {snr_db:.2f} dB | BER = {ber:.2e}"
    
    ax.scatter(
        np.real(rx_symbols), 
        np.imag(rx_symbols), 
        c='#0072B2', 
        s=0.5,
        alpha=0.15,
        label='Received Symbols',
        zorder=1
    )

    ax.scatter(
        np.real(ideal_constellation), 
        np.imag(ideal_constellation), 
        c='red', 
        marker='+', 
        s=40,
        linewidths=1.5,
        label='Ideal Points',
        zorder=2
    )

    ax.set_xlabel('In-Phase (I) [Normalized Amplitude]', fontweight='bold')
    ax.set_ylabel('Quadrature (Q) [Normalized Amplitude]', fontweight='bold')
    ax.set_title(title, fontweight='bold', pad=15)
    
    ax.axhline(0, color='black', linewidth=1.0, zorder=0)
    ax.axvline(0, color='black', linewidth=1.0, zorder=0)
    
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, color='#CCCCCC', linestyle='--', alpha=0.5, zorder=0)
    ax.tick_params(direction='in', right=True, top=True)
    
    legend = ax.legend(loc='upper right', frameon=True, edgecolor='black', fancybox=False)
    legend.get_frame().set_alpha(1.0)
    
    for handle in legend.legend_handles:
        handle.set_alpha(1.0)
        if hasattr(handle, 'set_sizes'):
            handle.set_sizes([30.0])

    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        print(f"✓ Diagram saved to: {save_path}")
        
    plt.show()


def plot_classical_wigig_heatmap(
    results: Dict,
    title: str = "Classical RF: BER vs SIR and Wi-Gig Interference",
    save_path: Optional[str] = None
) -> None:
    """Plot heatmap of Wi-Gig interference impact on Classical RF."""
    fig, ax = plt.subplots(figsize=(10, 7))
    
    sir_vals = results['sir_values']
    interference_pct = results['interference_percent_values']
    ber_matrix = results['ber_matrix']
    
    ber_matrix_plot = ber_matrix.copy()
    ber_matrix_plot[ber_matrix_plot < 1e-6] = 1e-6
    ber_matrix_log = np.log10(ber_matrix_plot)
    
    im = ax.imshow(
        ber_matrix_log,
        aspect='auto',
        origin='lower',
        extent=[sir_vals[0], sir_vals[-1], interference_pct[0], interference_pct[-1]],
        cmap='RdYlGn_r',
        interpolation='bilinear'
    )
    
    ax.set_xlabel('Signal-to-Interference Ratio (SIR) [dB]', fontsize=12, fontweight='bold')
    ax.set_ylabel('Wi-Gig Interference Span (%)', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    
    cbar = plt.colorbar(im, ax=ax, label='BER (log₁₀ scale)')
    
    levels = np.linspace(ber_matrix_log.min(), ber_matrix_log.max(), 8)
    contours = ax.contour(
        sir_vals, interference_pct, ber_matrix_log,
        levels=levels, colors='gray', alpha=0.3, linewidths=0.5
    )
    
    viable_level = -4
    if ber_matrix_log.min() < viable_level:
        ax.contourf(
            sir_vals, interference_pct, ber_matrix_log,
            levels=[-10, viable_level], colors=['#00FF00'], alpha=0.1
        )
    
    ax.grid(True, alpha=0.2, linestyle='--')
    ax.tick_params(direction='in', which='both', right=True, top=True)
    
    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        print(f"✓ Heatmap saved to: {save_path}")
    
    plt.show()


def plot_quantum_video_viability(
    results: Dict,
    title: str = "Quantum U-FSO: Compressed Video Viability",
    save_path: Optional[str] = None
) -> None:
    """Plot BER reconstruction curves for Quantum U-FSO video benchmark."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    colors = ['#000000', '#D55E00', '#0072B2', '#009E73', '#CC79A7']
    markers = ['o', 's', '^', 'D', 'v']
    
    VIDEO_BER_THRESHOLD = 1e-4
    
    for idx, (label, data) in enumerate(results.items()):
        ax.semilogy(
            data['alpha_values'], 
            data['final_error_values'], 
            linestyle='-', 
            marker=markers[idx % len(markers)],
            color=colors[idx % len(colors)],
            label=label,
            markeredgecolor='black',
            markeredgewidth=0.5
        )

    ax.set_xlabel('Atmospheric Attenuation Coefficient, $\\alpha$ (km$^{-1}$)', fontweight='bold')
    ax.set_ylabel('Reconstructed Bit Error Rate (BER)', fontweight='bold')
    ax.set_title(title, fontweight='bold', pad=15)
    
    max_alpha = max(results[list(results.keys())[0]]['alpha_values'])
    ax.set_xlim(0, max_alpha)
    ax.set_ylim(1e-6, 1.0)
    
    ax.axhline(VIDEO_BER_THRESHOLD, color='gray', linestyle='--', linewidth=1.5, 
               label='Video Threshold (10⁻⁴)')
    ax.fill_between([0, max_alpha], 1e-6, VIDEO_BER_THRESHOLD, color='#E6F0E6', 
                     alpha=0.5, zorder=0)
    
    ax.grid(True, which='major', axis='y', alpha=0.3, linestyle='-')
    ax.grid(True, which='both', axis='x', alpha=0.1, linestyle='-')
    ax.tick_params(direction='in', which='both', right=True, top=True)
    
    ax.legend(loc='lower right', ncol=1)
    
    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        print(f"✓ Plot saved to: {save_path}")
    
    plt.show()


def plot_quantum_transmittance(
    results: Dict,
    title: str = "Quantum U-FSO: Photon Transmittance vs Attenuation",
    save_path: Optional[str] = None
) -> None:
    """Plot channel transmittance and detection rate for Quantum U-FSO."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    alphas = results['alpha_values']
    t_channel = results['t_channel_mean']
    t_detection = results['t_detection_mean']
    
    ax.semilogy(
        alphas, t_channel, 
        linestyle='-', marker='o', color='#0072B2', 
        label='Channel Transmittance ($T_{FSO}$)',
        markeredgecolor='black', markeredgewidth=0.5
    )
    
    ax.semilogy(
        alphas, t_detection, 
        linestyle='--', marker='s', color='#D55E00', 
        label='Detection Rate ($\eta \cdot T_{FSO}$)',
        markeredgecolor='black', markeredgewidth=0.5
    )

    ax.set_xlabel('Atmospheric Attenuation Coefficient, $\\alpha$ (km$^{-1}$)', fontweight='bold')
    ax.set_ylabel('Transmission / Detection Probability (Log Scale)', fontweight='bold')
    ax.set_title(title, fontweight='bold', pad=15)
    
    ax.set_xlim(0, max(alphas))
    ax.set_ylim(1e-2, 1.5)
    
    ax.grid(True, which='major', axis='both', alpha=0.4, linestyle='-')
    ax.grid(True, which='minor', axis='y', alpha=0.1, linestyle='-')
    ax.tick_params(direction='in', which='both', right=True, top=True)
    
    ax.legend(loc='upper right', ncol=1)
    
    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        print(f"✓ Plot saved to: {save_path}")
    
    plt.show()


def plot_quantum_eve_attack(
    results: Dict,
    title: str = "Quantum U-FSO: Security Analysis - Intercept-Resend Attack",
    save_path: Optional[str] = None
) -> None:
    """Plot security metrics for eavesdropping attack detection."""
    fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(9, 10), sharex=True)
    
    x = results['interception_fractions'] * 100
    qber = results['sifted_qber_mean']
    actual_ratio = results['actual_ratio_mean']
    theo_ratio = results['theo_ratio_mean']
    
    fig.suptitle(title, y=0.98, fontweight='bold')

    # Subplot 1: Signal/Decoy Ratio
    color_ratio = '#0072B2'
    ax1.set_ylabel('Signal / Decoy Ratio', color=color_ratio, fontweight='bold')
    
    line_actual = ax1.plot(x, actual_ratio, marker='s', color=color_ratio, linestyle='-', 
                           linewidth=2, label='Measured Ratio (Bob)')
    line_theo = ax1.plot(x, theo_ratio, color='gray', linestyle='--', linewidth=2, 
                         label='Theoretical Ratio (Safe Baseline)')
    
    tolerance = 0.15
    lower_bound = np.array(theo_ratio) * (1 - tolerance)
    upper_bound = np.array(theo_ratio) * (1 + tolerance)
    ax1.fill_between(x, lower_bound, upper_bound, color='gray', alpha=0.15, 
                      label='Ratio Tolerance (±15%)')
    
    ax1.tick_params(axis='y', labelcolor=color_ratio)
    max_ratio = max(max(actual_ratio), max(theo_ratio))
    ax1.set_ylim(0, np.ceil(max_ratio) + 1)
    
    ax1.legend(loc='center right', frameon=False)
    ax1.grid(True, alpha=0.3, linestyle='--')

    # Subplot 2: Sifted QBER
    color_qber = '#D55E00'
    ax2.set_xlabel("Eve's Interception Fraction (%)", fontweight='bold')
    ax2.set_ylabel('Average Sifted QBER', color=color_qber, fontweight='bold')
    
    line_qber = ax2.plot(x, qber, marker='o', color=color_qber, linestyle='-', linewidth=2, 
                         label='Measured Sifted QBER')
    line_abort = ax2.axhline(0.11, color='red', linestyle=':', alpha=0.6, 
                             label='Quantum Abort Threshold (11%)')
    
    ax2.tick_params(axis='y', labelcolor=color_qber)
    ax2.set_ylim(0, 0.35)
    
    ax2.legend(loc='lower right', frameon=False)
    ax2.grid(True, alpha=0.3, linestyle='--')

    ax2.set_xlim(-3, 103)
    
    fig.tight_layout()
    plt.subplots_adjust(top=0.92)
    
    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        print(f"✓ Plot saved to: {save_path}")
    
    plt.show()


def plot_quantum_beam_splitter(
    results: Dict,
    title: str = "Quantum U-FSO: Security Analysis - Passive Beam Splitter Attack",
    save_path: Optional[str] = None
) -> None:
    """Plot BER comparison for passive interception attack."""
    fig, ax1 = plt.subplots(figsize=(9, 6))
    
    x = results['interception_fractions'] * 100
    bob_ber = results['bob_final_ber_mean']
    eve_ber = results['eve_final_ber_mean']
    
    umbral_dinamico = results['dynamic_threshold']
    alpha_usado = results['alpha_used']
    redundancia = results['repetition_factor']
    
    color_bob = '#0072B2'
    color_eve = '#D55E00'
    
    ax1.set_xlabel("Eve's Extraction Fraction (%)", fontweight='bold')
    ax1.set_ylabel('Reconstructed Video BER (Log Scale)', fontweight='bold')
    
    line1 = ax1.semilogy(x, bob_ber, marker='o', color=color_bob, linestyle='-', linewidth=2, 
                         label="Bob's BER (Legitimate Rx)")
    line2 = ax1.semilogy(x, eve_ber, marker='s', color=color_eve, linestyle='--', linewidth=2, 
                         label="Eve's BER (Attacker Rx)")
    
    ax1.axhline(1e-4, color='gray', linestyle=':', linewidth=1.5, label='_nolegend_')
    
    label_alerta = f'Anomalous Attenuation Alert (> {umbral_dinamico:.1f}%)'
    line_anomaly = ax1.axvline(x=umbral_dinamico, color='red', linestyle='-.', linewidth=2, 
                               alpha=0.8, label=label_alerta)
    
    ax1.fill_betweenx([1e-6, 1.0], umbral_dinamico, max(x) + 5, color='red', alpha=0.05)
    
    ax1.set_ylim(1e-6, 1.0)
    ax1.set_xlim(-3, max(x) + 3)
    
    lines = line1 + line2 + [line_anomaly]
    labels = [l.get_label() for l in lines]
    
    ax1.legend(lines, labels, loc='lower right', frameon=False)
    
    plt.title(f"{title} ($\\alpha = {alpha_usado}$ km$^{{-1}}$, N = {redundancia})", 
              pad=15, fontweight='bold')
    
    ax1.grid(True, which='major', alpha=0.3, linestyle='-')
    ax1.grid(True, which='minor', alpha=0.1, linestyle='-')
    ax1.tick_params(direction='in', which='both', right=True, top=True)
    
    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        print(f"✓ Plot saved to: {save_path}")
    
    plt.show()


def plot_quantum_turbulence(
    results: Dict,
    title: str = "Quantum U-FSO: Thermal Turbulence Impact",
    save_path: Optional[str] = None
) -> None:
    """Plot BER vs scintillation variance for thermal turbulence."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    sigma_vals = results['sigma_values']
    ber_vals = results['final_ber_mean']
    
    ax.semilogy(
        sigma_vals, ber_vals, 
        marker='o', color='#D55E00', linestyle='-', linewidth=2,
        label='Reconstructed BER (Log-Normal Fading)',
        markeredgecolor='black', markeredgewidth=0.5
    )
    
    ax.axhline(1e-4, color='gray', linestyle='--', linewidth=1.5, 
               label='Video Viability Threshold')
    
    ax.set_xlabel('Scintillation Variance, $\sigma_I^2$ (Log-Normal Model)', fontweight='bold')
    ax.set_ylabel('Bit Error Rate (BER)', fontweight='bold')
    ax.set_title(title, fontweight='bold', pad=15)
    
    ax.set_xlim(0, max(sigma_vals))
    ax.set_ylim(1e-6, 1.0)
    
    ax.grid(True, which='both', alpha=0.3, linestyle='--')
    ax.legend(loc='lower right', frameon=False)
    ax.tick_params(direction='in', which='both', right=True, top=True)
    
    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        print(f"✓ Plot saved to: {save_path}")
    
    plt.show()


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("\n" + "*" * 80)
    print("UNIFIED BENCHMARKING SUITE - Classical RF & Quantum U-FSO Systems")
    print("*" * 80)
    
    # =====================================================================
    # CLASSICAL RF CHANNEL BENCHMARKS
    # =====================================================================
    
    print("\n" + "=" * 80)
    print("CLASSICAL RF CHANNEL (60 GHz)")
    print("=" * 80)
    
    # Benchmark 1: BER vs SNR
    print("\n>>> Benchmark 1: BER vs SNR")
    results_classical_snr = benchmark_classical_ber_vs_snr(
        bitstream_size=200000,
        snr_range=np.linspace(10, 30, 30),
        num_trials=3
    )
    plot_classical_ber_vs_snr(
        results_classical_snr,
        save_path="01_classical_ber_vs_snr.png"
    )
    
    # Benchmark 2: I/Q Constellation
    print("\n>>> Benchmark 2: I/Q Constellation Diagram")
    setup_classical = ClassicalSetup(fspl_variance_db=CLASSICAL_BASE_CONFIG['FSPL_VARIANCE_DB'])
    iq_config = CLASSICAL_BASE_CONFIG.copy()
    
    ideal_constellation, rx_symbols, actual_snr, ber = benchmark_classical_iq_constellation(
        setup_classical,
        config=iq_config,
        bitstream_size=10000,
        verbose=True
    )
    plot_classical_iq_constellation(
        ideal_constellation,
        rx_symbols,
        actual_snr,
        ber,
        save_path="02_classical_constellation.png"
    )
    
    # Benchmark 3: Wi-Gig Heatmap
    print("\n>>> Benchmark 3: Wi-Gig Interference Heatmap")
    results_classical_wigig = benchmark_classical_wigig_heatmap(
        setup_classical,
        bitstream_size=200000,
        sir_range=np.linspace(0, 30.0, 15),
        interference_percent_range=np.linspace(0.0, 100.0, 15),
        num_trials=3,
        verbose=True
    )
    plot_classical_wigig_heatmap(
        results_classical_wigig,
        save_path="03_classical_wigig_heatmap.png"
    )
    
    # Benchmark 4: Occlusion
    print("\n>>> Benchmark 4: BER vs Occlusion Attenuation")
    results_classical_occ = benchmark_classical_ber_vs_occlusion(
        setup_classical,
        bitstream_size=10000,
        atten_range=np.linspace(10, 25, 40),
        num_trials=3
    )
    plot_classical_ber_vs_occlusion(
        results_classical_occ,
        save_path="04_classical_occlusion.png"
    )
    
    # =====================================================================
    # QUANTUM U-FSO CHANNEL BENCHMARKS
    # =====================================================================
    
    print("\n" + "=" * 80)
    print("QUANTUM U-FSO CHANNEL (850 nm)")
    print("=" * 80)
    
    # Benchmark 5: Video Viability
    print("\n>>> Benchmark 5: Video Transmission Viability")
    alphas_quantum = np.linspace(0.1, 4.0, 20)
    results_quantum_video = benchmark_quantum_video_viability(
        bitstream_size=1000,
        alpha_range=alphas_quantum,
        redundancies=[100, 150, 200, 250],
        num_trials=1,
        verbose=True
    )
    plot_quantum_video_viability(
        results_quantum_video,
        save_path="05_quantum_video_viability.png"
    )
    
    # Benchmark 6: Channel Transmittance
    print("\n>>> Benchmark 6: Photon Transmittance vs Atmospheric Attenuation")
    results_quantum_transmittance = benchmark_quantum_transmittance_vs_smog(
        bitstream_size=5000,
        alpha_range=alphas_quantum,
        num_trials=3,
        verbose=True
    )
    plot_quantum_transmittance(
        results_quantum_transmittance,
        save_path="06_quantum_transmittance.png"
    )
    
    # Benchmark 7: Thermal Turbulence
    print("\n>>> Benchmark 7: Thermal Turbulence Impact")
    results_quantum_turbulence = benchmark_quantum_thermal_turbulence(
        bitstream_size=5000,
        sigma_range=np.linspace(0.01, 1.0, 15),
        num_trials=3,
        verbose=True
    )
    plot_quantum_turbulence(
        results_quantum_turbulence,
        save_path="07_quantum_turbulence.png"
    )
    
    # Benchmark 8: Security - Eve Attack
    print("\n>>> Benchmark 8: Security Analysis - Intercept-Resend Attack")
    results_quantum_eve = benchmark_quantum_eve_attack(
        bitstream_size=5000,
        interception_range=np.linspace(0, 1, 20),
        num_trials=3,
        verbose=True
    )
    plot_quantum_eve_attack(
        results_quantum_eve,
        save_path="08_quantum_eve_attack.png"
    )
    
    # Benchmark 9: Security - Beam Splitter Attack
    print("\n>>> Benchmark 9: Security Analysis - Beam Splitter Attack")
    results_quantum_beamsplitter = benchmark_quantum_beam_splitter_attack(
        bitstream_size=10000,
        interception_range=np.linspace(0, 0.9, 15),
        num_trials=1,
        verbose=True
    )
    plot_quantum_beam_splitter(
        results_quantum_beamsplitter,
        save_path="09_quantum_beam_splitter.png"
    )
    
    print("\n" + "*" * 80)
    print("BENCHMARKING SUITE COMPLETED")
    print("All plots have been saved to the current directory.")
    print("*" * 80)
