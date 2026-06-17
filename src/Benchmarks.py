import copy
import matplotlib.pyplot as plt
from src.run_simulation import run_single_simulation

# Global Aesthetic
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

class QuantumBenchmark:
    def __init__(self, tx_base_params, ch_base_params, rx_base_params, pulse_frequency=1e9):
        self.tx_base = tx_base_params
        self.ch_base = ch_base_params
        self.rx_base = rx_base_params
        self.pulse_frequency = pulse_frequency

    def run_alpha_sweep(self, alpha_values, repetition_factors, plot=True):
        """Ejecuta barrido de atenuación atmosférica."""
        results = []
        
        for rep_factor in repetition_factors:
            for alpha in alpha_values:
                tx_params = copy.deepcopy(self.tx_base)
                tx_params['repetition_factor'] = rep_factor
                
                ch_params = copy.deepcopy(self.ch_base)
                ch_params['alpha_att'] = alpha
                
                rx_params = copy.deepcopy(self.rx_base)
                rx_params['repetition_factor'] = rep_factor
                
                metrics = run_single_simulation(
                    tx_params, ch_params, rx_params, self.pulse_frequency
                )
                
                results.append({
                    'repetition_factor': rep_factor,
                    'alpha_att': alpha,
                    'metrics': metrics
                })
                
        if plot:
            self._plot_results(results, 'alpha_att', 'Atmospheric Attenuation (dB/km)', repetition_factors)
        return results

    def run_distance_sweep(self, distance_values, repetition_factors, plot=True):
        """Ejecuta barrido de distancia del canal."""
        results = []
        
        for rep_factor in repetition_factors:
            for dist in distance_values:
                tx_params = copy.deepcopy(self.tx_base)
                tx_params['repetition_factor'] = rep_factor
                
                ch_params = copy.deepcopy(self.ch_base)
                ch_params['distance'] = dist
                
                rx_params = copy.deepcopy(self.rx_base)
                rx_params['repetition_factor'] = rep_factor
                
                metrics = run_single_simulation(
                    tx_params, ch_params, rx_params, self.pulse_frequency
                )
                
                results.append({
                    'repetition_factor': rep_factor,
                    'distance': dist,
                    'metrics': metrics
                })
                
        if plot:
            self._plot_results(results, 'distance', 'Distance (m)', repetition_factors)
        return results

    def _plot_results(self, results, x_key, x_label, repetition_factors):
        """Genera gráficas de BER y Bitrate lado a lado."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        markers = ['o', 's', '^', 'D', 'v']
        
        for i, rep in enumerate(repetition_factors):
            # Extraer subconjunto de datos para este factor de repetición
            data = [r for r in results if r['repetition_factor'] == rep]
            
            x_vals = [r[x_key] for r in data]
            ber_vals = [r['metrics']['BER'] for r in data]
            bitrate_vals = [r['metrics']['Bitrate_bps'] for r in data]
            
            marker = markers[i % len(markers)]
            
            # Subplot 1: BER
            ax1.plot(x_vals, ber_vals, marker=marker, label=f'Rep: {rep}')
            
            # Subplot 2: Bitrate
            ax2.plot(x_vals, bitrate_vals, marker=marker, label=f'Rep: {rep}')

        # Configuración de ejes BER
        ax1.set_xlabel(x_label)
        ax1.set_ylabel('Bit Error Rate (BER)')
        ax1.set_yscale('log')
        ax1.grid(True, which="both", ls="--", alpha=0.4)
        ax1.legend()

        # Configuración de ejes Bitrate
        ax2.set_xlabel(x_label)
        ax2.set_ylabel('Bitrate (bps)')
        ax2.set_yscale('log')
        ax2.grid(True, which="both", ls="--", alpha=0.4)
        ax2.legend()

        plt.show()