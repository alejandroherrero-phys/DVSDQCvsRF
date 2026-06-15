"""
Main Quantum Channel Simulator.

Orchestrates the complete U-FSO quantum communication simulation pipeline:
Alice → Channel → Bob (with optional Eve attacks).
"""

import numpy as np
from transmitter.photonic_emission import PhotnicTransmitter
from receiver.detector import SinglePhotonDetector
from receiver.measurements import QuantumMeasurement
from receiver.base_sifting import BaseSifter
from receiver.bitstream_reconstruction import BitstreamReconstructor
from channel.atmospheric_attenuation import AtmosphericAttenuation
from channel.coupling_and_geometric_loss import GeometricAndCouplingLoss
from channel.thermal_scintillation import ThermalScintillation
from channel.decoherence import QuantumDecoherence
from attacker.simple_intercept import PassiveBeamSplitterAttack
from attacker.intercept_and_resend import SimpleInterceptAndResend


class QuantumChannelSimulator:
    """
    Complete U-FSO quantum key distribution simulator.
    
    Simulates the quantum channel from Alice's transmission through various
    atmospheric effects and Bob's reception/reconstruction.
    """
    
    def __init__(self, config=None):
        """
        Initialize simulator with configuration.
        
        Args:
            config: Dictionary with simulation parameters (see defaults below)
        """
        # Default configuration
        defaults = {
            # Alice & Bob setup
            'repetition_factor': 50,
            'mu_signal': 0.5,
            'mu_decoy': 0.1,
            'ratio_signal_pulses': 0.8,
            'detector_efficiency': 0.4,
            'dark_count_prob': 1e-5,
            
            # Channel parameters
            'distance_m': 450.0,
            'wavelength': 850e-9,
            'transmit_aperture': 0.1,
            'receiver_aperture': 0.1,
            'coupling_loss_db': 3.0,
            'alpha_attenuation': 1.5,  # Atmospheric
            'sigma_i_squared': 0.1,    # Scintillation
            'decoherence_flip_prob': 0.02,
            'pulse_rate_hz': 1e8,
            
            # Feature toggles
            'use_decoy_states': True,
            'apply_geometric_loss': True,
            'apply_atmospheric_loss': True,
            'apply_scintillation': True,
            'apply_decoherence': True,
            'apply_eve_intercept_resend': False,
            'apply_eve_passive_tap': False,
            'eve_interception_fraction': 0.5,
            
            # Seeds for reproducibility
            'seed': 42
        }
        
        self.config = {**defaults, **(config or {})}
        self._init_components()
    
    def _init_components(self):
        """Initialize all quantum channel components."""
        seed = self.config['seed']
        
        # Transmitter
        self.transmitter = PhotnicTransmitter(
            repetition_factor=self.config['repetition_factor'],
            mu_signal=self.config['mu_signal'],
            mu_decoy=self.config['mu_decoy'],
            ratio_signal_pulses=self.config['ratio_signal_pulses'],
            use_decoy_states=self.config['use_decoy_states'],
            seed=seed
        )
        
        # Receiver
        self.detector = SinglePhotonDetector(
            efficiency=self.config['detector_efficiency'],
            dark_count_prob=self.config['dark_count_prob'],
            seed=seed + 1
        )
        self.measurement = QuantumMeasurement(seed=seed + 2)
        self.sifter = BaseSifter()
        self.reconstructor = BitstreamReconstructor(
            repetition_factor=self.config['repetition_factor']
        )
        
        # Channel imperfections
        self.attenuation = AtmosphericAttenuation(seed=seed + 3)
        self.geometric_loss = GeometricAndCouplingLoss(seed=seed + 4)
        self.scintillation = ThermalScintillation(seed=seed + 5)
        self.decoherence_model = QuantumDecoherence(seed=seed + 6)
        
        # Attackers
        self.eve_intercept_resend = SimpleInterceptAndResend(seed=seed + 7)
        self.eve_passive_tap = PassiveBeamSplitterAttack(seed=seed + 8)
    
    def run(self, video_bitstream=None, num_bits=10000):
        """
        Execute complete simulation pipeline.
        
        Args:
            video_bitstream: Input bitstream (if None, random bits generated)
            num_bits: Number of bits to simulate (if bitstream is None)
            
        Returns:
            Dictionary with complete simulation results
        """
        # Generate or validate bitstream
        if video_bitstream is not None:
            video_bitstream = np.asarray(video_bitstream, dtype=int)
            num_bits = len(video_bitstream)
        else:
            video_bitstream = np.random.randint(0, 2, size=num_bits)
        
        # ========== STEP 1: ALICE'S TRANSMISSION ==========
        # Transmit quantum states (no FEC in this version)
        alice_data = self.transmitter.transmit(video_bitstream)
        channel_photons = alice_data['photon_counts'].copy()
        channel_bits = alice_data['redundant_bits'].copy()
        
        # ========== STEP 1.5: EVE ATTACKS (if enabled) ==========
        eve_ber = 0.5
        if self.config['apply_eve_intercept_resend']:
            channel_photons, channel_bits, eve_stats = self.eve_intercept_resend.attack(
                channel_photons, channel_bits,
                self.config['eve_interception_fraction']
            )
        
        eve_passive_ber = 0.5
        if self.config['apply_eve_passive_tap']:
            eve_reconstructed, channel_photons, eve_tap_stats = self.eve_passive_tap.attack(
                channel_photons, alice_data,
                self.config['eve_interception_fraction'],
                eve_detector_efficiency=1.0
            )
            eve_passive_ber = np.mean(eve_reconstructed != video_bitstream)
        
        # ========== STEP 2: CHANNEL PROPAGATION ==========
        # Geometric loss (beam divergence + coupling)
        if self.config['apply_geometric_loss']:
            channel_photons, geo_stats = self.geometric_loss.apply(
                channel_photons,
                distance_m=self.config['distance_m'],
                wavelength=self.config['wavelength'],
                transmit_aperture=self.config['transmit_aperture'],
                receiver_aperture=self.config['receiver_aperture'],
                coupling_loss_db=self.config['coupling_loss_db']
            )
        
        # Atmospheric absorption (smog)
        if self.config['apply_atmospheric_loss']:
            channel_photons, atm_stats = self.attenuation.apply(
                channel_photons,
                distance_m=self.config['distance_m'],
                alpha_attenuation=self.config['alpha_attenuation']
            )
        
        # Thermal scintillation (turbulence)
        if self.config['apply_scintillation']:
            channel_photons, scint_stats = self.scintillation.apply(
                channel_photons,
                sigma_i_squared=self.config['sigma_i_squared']
            )
        
        # Polarization decoherence
        if self.config['apply_decoherence']:
            channel_bits, decoh_stats = self.decoherence_model.apply(
                channel_bits,
                flip_probability=self.config['decoherence_flip_prob']
            )
        
        # ========== STEP 3: BOB'S RECEPTION ==========
        # Update Alice's data with channel-modified bits
        alice_data['redundant_bits'] = channel_bits
        
        # Detect photons
        detector_clicks, surviving_photons = self.detector.detect(channel_photons)
        
        # Measure quantum states
        measurement_data = self.measurement.perform_measurements(detector_clicks, alice_data)
        
        # ========== STEP 4: BOB'S SIFTING & ANALYSIS ==========
        # Sift by matching bases
        sifted_data = self.sifter.sift_by_basis(alice_data, measurement_data)
        
        # Analyze decoy states (only if enabled)
        if self.config['use_decoy_states']:
            decoy_stats = self.sifter.analyze_decoy_yield(
                alice_data, measurement_data,
                self.config['detector_efficiency'],
                self.config['dark_count_prob']
            )
        else:
            # Plain BB84: no decoy state analysis
            decoy_stats = {
                'actual_signal_yield': 0,
                'actual_decoy_yield': 0,
                'actual_ratio': 0,
                'theo_signal_yield': 0,
                'theo_decoy_yield': 0,
                'theo_ratio': 0
            }
        
        # ========== STEP 5: BOB'S RECONSTRUCTION ==========
        reconstruction_result = self.reconstructor.reconstruct(
            measurement_data['measured_bits'],
            alice_data,
            detector_clicks
        )
        
        final_video_bits = reconstruction_result['reconstructed_bits']
        
        # ========== STEP 6: METRICS & STATISTICS ==========
        error_stats = self.reconstructor.calculate_reconstruction_errors(
            final_video_bits, video_bitstream
        )
        
        results = {
            'input_bitstream': video_bitstream,
            'output_bitstream': final_video_bits,
            'qber_raw': reconstruction_result['average_qber'],
            'ber_final': error_stats['bit_error_rate'],
            'decoy_stats': decoy_stats,
            'eve_intercept_resend_ber': eve_ber,
            'eve_passive_tap_ber': eve_passive_ber,
            'total_pulses': len(measurement_data['measured_bits']),
            'successful_clicks': np.sum(detector_clicks),
            'click_rate': np.sum(detector_clicks) / len(detector_clicks) if len(detector_clicks) > 0 else 0,
            'success_rate': error_stats['success_rate']
        }
        
        return results


if __name__ == "__main__":
    # Example: Run a simple simulation
    config = {
        'repetition_factor': 50,
        'apply_atmospheric_loss': True,
        'apply_geometric_loss': True,
        'apply_scintillation': True,
        'use_fec': True
    }
    
    sim = QuantumChannelSimulator(config)
    results = sim.run(num_bits=5000)
    
    print("\n" + "="*60)
    print("QUANTUM CHANNEL SIMULATION RESULTS")
    print("="*60)
    print(f"Raw QBER (Physical Layer):  {results['qber_raw']*100:.2f}%")
    print(f"Final BER (Video Layer):    {results['ber_final']*100:.4f}%")
    print(f"Click Rate:                 {results['click_rate']*100:.1f}%")
    print(f"Signal/Decoy Ratio:         {results['decoy_stats']['actual_ratio']:.4f}")
    print(f"Eve Eavesdropping BER:      {results['eve_ber']*100:.2f}%")
    print("="*60)
