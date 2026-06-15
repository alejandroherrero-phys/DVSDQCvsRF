"""
Quantum Channel Benchmarking Suite.

Provides systematic performance evaluation of U-FSO quantum channel under
various atmospheric conditions and attack scenarios.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from run_simulation import QuantumChannelSimulator


class QuantumChannelBenchmarks:
    """
    Comprehensive benchmarking for quantum channel performance.
    
    Evaluates:
    - BER vs atmospheric attenuation
    - Transmittance degradation over distance
    - Eve's eavesdropping capability
    - Beam splitter attack vulnerability
    - Thermal turbulence effects
    """
    
    def __init__(self):
        """Initialize benchmark suite."""
        # Configure matplotlib for scientific publications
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
            'lines.markersize': 7
        })
    
    def benchmark_ber_vs_attenuation(self, alpha_range=None, redundancies=None,
                                      bitstream_size=50000, num_trials=3,
                                      verbose=False):
        """
        Measure video reconstruction error vs atmospheric attenuation.
        
        Evaluates how increased smog (higher alpha) degrades the link,
        and whether increasing redundancy helps.
        
        Args:
            alpha_range: Attenuation coefficients to test (km^-1)
            redundancies: Repetition factors to evaluate
            bitstream_size: Bits per trial
            num_trials: Number of independent trials per condition
            verbose: Print detailed results
            
        Returns:
            Dictionary with results for each redundancy level
        """
        if alpha_range is None:
            alpha_range = np.linspace(0.1, 10.0, 15)
        if redundancies is None:
            redundancies = [50, 100, 150, 200, 250]
        
        print("="*80)
        print("BENCHMARK: VIDEO BER VS ATMOSPHERIC ATTENUATION")
        print("="*80)
        
        results = {}
        
        for rep_factor in redundancies:
            print(f"\n[Redundancy Factor: {rep_factor}]")
            
            ber_values = []
            
            for alpha in alpha_range:
                trial_bers = []
                
                for trial in range(num_trials):
                    config = {
                        'repetition_factor': rep_factor,
                        'alpha_attenuation': alpha,
                        'apply_atmospheric_loss': True,
                        'apply_geometric_loss': True,
                        'apply_scintillation': True,
                        'seed': trial
                    }
                    
                    sim = QuantumChannelSimulator(config)
                    result = sim.run(num_bits=bitstream_size)
                    trial_bers.append(result['ber_final'])
                
                mean_ber = np.mean(trial_bers)
                ber_values.append(mean_ber)
                
                if verbose or alpha in [alpha_range[0], alpha_range[-1]]:
                    print(f"  α={alpha:.2f} km⁻¹: BER={mean_ber*100:.4f}%")
            
            results[f"N = {rep_factor}"] = {
                'alpha_values': alpha_range,
                'ber_values': ber_values
            }
        
        return results
    
    def benchmark_transmittance(self, alpha_range=None, bitstream_size=50000,
                                 num_trials=3, verbose=False):
        """
        Measure channel transmittance vs atmospheric attenuation.
        
        Tracks both photon survival through the FSO channel and effective
        detection rate after accounting for detector efficiency.
        
        Args:
            alpha_range: Attenuation coefficients to test
            bitstream_size: Bits per trial
            num_trials: Number of trials per condition
            verbose: Print detailed results
            
        Returns:
            Dictionary with transmittance statistics
        """
        if alpha_range is None:
            alpha_range = np.linspace(0.1, 10.0, 20)
        
        print("\n" + "="*80)
        print("BENCHMARK: CHANNEL TRANSMITTANCE VS ATMOSPHERIC ATTENUATION")
        print("="*80)
        
        results = {
            'alpha_values': alpha_range,
            'transmittance_mean': [],
            'detection_rate_mean': []
        }
        
        for alpha in alpha_range:
            alpha_transmittances = []
            
            for trial in range(num_trials):
                config = {
                    'alpha_attenuation': alpha,
                    'apply_atmospheric_loss': True,
                    'apply_geometric_loss': True,
                    'apply_scintillation': True,
                    'seed': trial
                }
                
                sim = QuantumChannelSimulator(config)
                result = sim.run(num_bits=bitstream_size)
                
                # Transmittance = (successful clicks) / (total pulses)
                transmittance = result['click_rate']
                alpha_transmittances.append(transmittance)
            
            mean_transmittance = np.mean(alpha_transmittances)
            detection_rate = mean_transmittance * sim.config['detector_efficiency']
            
            results['transmittance_mean'].append(mean_transmittance)
            results['detection_rate_mean'].append(detection_rate)
            
            if verbose:
                print(f"α={alpha:.2f}: T={mean_transmittance:.4f}, Det.={detection_rate:.4f}")
        
        return results
    
    def benchmark_eve_intercept_resend(self, interception_range=None,
                                        bitstream_size=50000, num_trials=3,
                                        verbose=False):
        """
        Measure detection of intercept-and-resend attack.
        
        Tracks how Decoy State analysis reveals Eve's presence through
        yield anomalies and QBER increases.
        
        Args:
            interception_range: Eve's interception fractions to test (0-1)
            bitstream_size: Bits per trial
            num_trials: Number of trials
            verbose: Print results
            
        Returns:
            Dictionary with security metrics
        """
        if interception_range is None:
            interception_range = np.linspace(0.0, 1.0, 11)
        
        print("\n" + "="*80)
        print("BENCHMARK: INTERCEPT-AND-RESEND ATTACK DETECTION")
        print("="*80)
        
        results = {
            'interception_fractions': interception_range,
            'qber_mean': [],
            'signal_yield_mean': [],
            'decoy_yield_mean': [],
            'eve_ber_mean': []
        }
        
        for frac in interception_range:
            qber_trials = []
            signal_yield_trials = []
            decoy_yield_trials = []
            eve_ber_trials = []
            
            for trial in range(num_trials):
                config = {
                    'apply_eve_simple': True,
                    'eve_interception_fraction': frac,
                    'alpha_attenuation': 0.5,
                    'apply_atmospheric_loss': True,
                    'seed': trial
                }
                
                sim = QuantumChannelSimulator(config)
                result = sim.run(num_bits=bitstream_size)
                
                qber_trials.append(result['qber_raw'])
                signal_yield_trials.append(result['decoy_stats']['actual_signal_yield'])
                decoy_yield_trials.append(result['decoy_stats']['actual_decoy_yield'])
                eve_ber_trials.append(result['eve_ber'])
            
            results['qber_mean'].append(np.mean(qber_trials))
            results['signal_yield_mean'].append(np.mean(signal_yield_trials))
            results['decoy_yield_mean'].append(np.mean(decoy_yield_trials))
            results['eve_ber_mean'].append(np.mean(eve_ber_trials))
            
            if verbose:
                frac_pct = frac * 100
                print(f"{frac_pct:5.1f}% interception: QBER={results['qber_mean'][-1]*100:.2f}%, Eve BER={results['eve_ber_mean'][-1]*100:.2f}%")
        
        return results
    
    def benchmark_beam_splitter_attack(self, interception_range=None,
                                       test_alpha=1.5, bitstream_size=50000,
                                       num_trials=3, verbose=False):
        """
        Measure stealth of passive beam splitter attack.
        
        Evaluates how well Eve can extract information using a passive tap,
        and at what extraction level the link shows signs of compromise.
        
        Args:
            interception_range: Beam splitter tap fractions to test
            test_alpha: Atmospheric attenuation for this test
            bitstream_size: Bits per trial
            num_trials: Number of trials
            verbose: Print results
            
        Returns:
            Dictionary with attack effectiveness
        """
        if interception_range is None:
            interception_range = np.linspace(0.0, 0.9, 10)
        
        print("\n" + "="*80)
        print(f"BENCHMARK: BEAM SPLITTER ATTACK (α={test_alpha} km⁻¹)")
        print("="*80)
        
        # Dynamic threshold calculation
        sigma_i_2 = 0.1
        rel_scintillation = np.sqrt(np.exp(sigma_i_2) - 1)
        threshold = 3.0 + (rel_scintillation * 15.0) * np.exp(0.3 * test_alpha)
        threshold = min(threshold, 60.0)
        
        results = {
            'interception_fractions': interception_range,
            'bob_ber_mean': [],
            'eve_ber_mean': [],
            'dynamic_threshold': threshold,
            'alpha_used': test_alpha
        }
        
        for frac in interception_range:
            bob_ber_trials = []
            eve_ber_trials = []
            
            for trial in range(num_trials):
                config = {
                    'apply_eve_passive_tap': True,
                    'eve_interception_fraction': frac,
                    'alpha_attenuation': test_alpha,
                    'apply_atmospheric_loss': True,
                    'seed': trial
                }
                
                sim = QuantumChannelSimulator(config)
                result = sim.run(num_bits=bitstream_size)
                
                bob_ber_trials.append(result['ber_final'])
                eve_ber_trials.append(result['eve_passive_tap_ber'])
            
            results['bob_ber_mean'].append(np.mean(bob_ber_trials))
            results['eve_ber_mean'].append(np.mean(eve_ber_trials))
        
        return results
    
    def benchmark_turbulence_effects(self, sigma_range=None, bitstream_size=50000,
                                      num_trials=3, verbose=False):
        """
        Measure impact of thermal turbulence (scintillation).
        
        Evaluates how hot urban surfaces (Calle Alcalá asphalt) degrade
        the quantum link through refractive index variations.
        
        Args:
            sigma_range: Scintillation variances to test
            bitstream_size: Bits per trial
            num_trials: Number of trials
            verbose: Print results
            
        Returns:
            Dictionary with turbulence effects
        """
        if sigma_range is None:
            sigma_range = np.linspace(0.01, 1.0, 15)
        
        print("\n" + "="*80)
        print("BENCHMARK: THERMAL TURBULENCE EFFECTS")
        print("="*80)
        
        results = {
            'sigma_values': sigma_range,
            'ber_mean': [],
            'click_rate_mean': []
        }
        
        for sigma in sigma_range:
            ber_trials = []
            click_rate_trials = []
            
            for trial in range(num_trials):
                config = {
                    'sigma_i_squared': sigma,
                    'apply_scintillation': True,
                    'alpha_attenuation': 1.0,  # Moderate smog
                    'apply_atmospheric_loss': True,
                    'seed': trial
                }
                
                sim = QuantumChannelSimulator(config)
                result = sim.run(num_bits=bitstream_size)
                
                ber_trials.append(result['ber_final'])
                click_rate_trials.append(result['click_rate'])
            
            results['ber_mean'].append(np.mean(ber_trials))
            results['click_rate_mean'].append(np.mean(click_rate_trials))
            
            if verbose:
                print(f"σ²={sigma:.3f}: BER={results['ber_mean'][-1]*100:.4f}%, Click Rate={results['click_rate_mean'][-1]*100:.1f}%")
        
        return results


def plot_ber_benchmark(results, title="Video BER vs Atmospheric Attenuation", save_path=None):
    """Plot BER results."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    colors = ['#000000', '#D55E00', '#0072B2', '#009E73', '#CC79A7']
    markers = ['o', 's', '^', 'D', 'v']
    
    for idx, (label, data) in enumerate(results.items()):
        ax.semilogy(
            data['alpha_values'], data['ber_values'],
            linestyle='-', marker=markers[idx % len(markers)],
            color=colors[idx % len(colors)], label=label,
            markeredgecolor='black', markeredgewidth=0.5
        )
    
    ax.axhline(1e-4, color='gray', linestyle='--', linewidth=1.5, label='Video Threshold (10⁻⁴)')
    ax.fill_between([0, max(results[list(results.keys())[0]]['alpha_values'])],
                    1e-6, 1e-4, color='#E6F0E6', alpha=0.5, zorder=0)
    
    ax.set_xlabel('Atmospheric Attenuation Coefficient, α (km⁻¹)')
    ax.set_ylabel('Reconstructed Bit Error Rate (BER)')
    ax.set_title(title, pad=15)
    ax.set_xlim(0, max(results[list(results.keys())[0]]['alpha_values']))
    ax.set_ylim(1e-6, 1.0)
    ax.grid(True, which='major', axis='y', alpha=0.3)
    ax.legend(loc='lower right')
    
    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    benchmarks = QuantumChannelBenchmarks()
    
    # Run selected benchmarks
    RUN_BER = True
    RUN_TRANSMITTANCE = False
    RUN_INTERCEPT = False
    RUN_BEAM_SPLITTER = False
    RUN_TURBULENCE = False
    
    if RUN_BER:
        print("\n>>> Running BER Benchmark...")
        ber_results = benchmarks.benchmark_ber_vs_attenuation(
            alpha_range=np.linspace(0.1, 4.0, 10),
            redundancies=[100, 200],
            bitstream_size=10000,
            num_trials=2,
            verbose=True
        )
        plot_ber_benchmark(ber_results)
    
    if RUN_TRANSMITTANCE:
        print("\n>>> Running Transmittance Benchmark...")
        transmit_results = benchmarks.benchmark_transmittance(verbose=True)
    
    if RUN_INTERCEPT:
        print("\n>>> Running Intercept-Resend Benchmark...")
        intercept_results = benchmarks.benchmark_eve_intercept_resend(verbose=True)
    
    if RUN_BEAM_SPLITTER:
        print("\n>>> Running Beam Splitter Benchmark...")
        bs_results = benchmarks.benchmark_beam_splitter_attack(verbose=True)
    
    if RUN_TURBULENCE:
        print("\n>>> Running Turbulence Benchmark...")
        turb_results = benchmarks.benchmark_turbulence_effects(verbose=True)
