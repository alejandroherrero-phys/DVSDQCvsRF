"""
Passive Beam Splitter Attack Module.

Models Eve's stealthy attack using a beam splitter to passively tap the quantum channel.
"""

import numpy as np


class PassiveBeamSplitterAttack:
    """
    Simulates Eve's basic Intercept-and-Resend (Capture-and-Retransmit) attack.
    
    Eve intercepts a fraction of the beam, measures it in random bases,
    and resends her measurement results to Bob.
    """
    
    def __init__(self, seed=None):
        """
        Initialize beam splitter attack model.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.rng = np.random.default_rng(seed)
    
    def attack(self, channel_photons, alice_data, interception_fraction=0.5,
               eve_detector_efficiency=1.0):
        """
        Perform passive beam splitting attack.
        
        Eve's strategy:
        1. Tap interception_fraction of beam via 50/50 beam splitter
        2. Measure tapped photons independently (no interference with Bob's link)
        3. Attempt reconstruction using majority voting
        
        This attack:
        - Doesn't degrade Bob's signal (passive)
        - Gives Eve noisy version of the data
        - Can be detected via Decoy State analysis
        
        Args:
            channel_photons: Photon counts in channel
            alice_data: Original transmission data from Alice
            interception_fraction: Fraction of beam diverted to Eve (0.0 to 1.0)
            eve_detector_efficiency: Quality of Eve's detectors (0.0 to 1.0)
            
        Returns:
            eve_reconstructed_bits: Bits Eve recovers via majority voting
            bob_photons: Remaining photons for Bob (unchanged)
            eve_attack_stats: Attack performance metrics
        """
        num_pulses = len(channel_photons)
        
        # Step 1: Physical beam splitting (binomial sampling)
        eve_photons = self.rng.binomial(channel_photons, interception_fraction)
        bob_photons = channel_photons - eve_photons
        
        # Step 2: Eve's photon detection with efficiency
        eve_surviving = self.rng.binomial(eve_photons, eve_detector_efficiency)
        eve_clicks = eve_surviving > 0
        
        # Step 3: Eve's measurement (random basis, 75% success rate on average)
        eve_bases = self.rng.integers(0, 2, size=num_pulses)
        basis_match_eve = alice_data['bases'] == eve_bases
        
        random_bits_eve = self.rng.integers(0, 2, size=num_pulses)
        physical_meas_eve = np.where(basis_match_eve, alice_data['redundant_bits'], random_bits_eve)
        measured_bits_eve = np.where(eve_clicks, physical_meas_eve, random_bits_eve)
        
        # Step 4: Reconstruct logical bits using majority voting
        num_original_bits = len(alice_data['original_bits'])
        repetition_factor = len(channel_photons) // num_original_bits
        
        eve_reconstructed_bits = np.zeros(num_original_bits, dtype=int)
        
        # Reshape measurements into blocks
        eve_clicks_matrix = eve_clicks.reshape((num_original_bits, repetition_factor))
        measured_matrix_eve = measured_bits_eve.reshape((num_original_bits, repetition_factor))
        
        for i in range(num_original_bits):
            # Majority voting on ALL measurements (including basis mismatches)
            block_measurements = measured_matrix_eve[i][eve_clicks_matrix[i]]
            
            if len(block_measurements) > 0:
                counts = np.bincount(block_measurements, minlength=2)
                eve_reconstructed_bits[i] = np.argmax(counts)
            else:
                # No clicks on this block: random guess
                eve_reconstructed_bits[i] = self.rng.integers(0, 2)
        
        # Count reconstruction errors
        eve_errors = np.sum(eve_reconstructed_bits != alice_data['original_bits'])
        eve_ber = eve_errors / num_original_bits if num_original_bits > 0 else 0.5
        
        eve_attack_stats = {
            'interception_fraction': interception_fraction,
            'eve_detector_efficiency': eve_detector_efficiency,
            'eve_photons_tapped': np.sum(eve_photons),
            'eve_total_clicks': np.sum(eve_clicks),
            'eve_ber': eve_ber,
            'bob_photons_remaining': np.sum(bob_photons)
        }
        
        return eve_reconstructed_bits, bob_photons, eve_attack_stats
