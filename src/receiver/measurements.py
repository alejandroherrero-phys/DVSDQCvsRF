"""
Quantum Measurement Module for Bob's Receiver.

Handles basis selection, measurement collapse, and physical layer metrics.
"""

import numpy as np


class QuantumMeasurement:
    """
    Simulates quantum measurement process on received states.
    
    Bob randomly chooses measurement bases and collapses quantum states.
    """
    
    def __init__(self, seed=None):
        """
        Initialize measurement system.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.rng = np.random.default_rng(seed)
    
    def perform_measurements(self, detector_clicks, alice_data):
        """
        Measure received quantum states.
        
        Args:
            detector_clicks: Boolean array of detection events
            alice_data: Dictionary from transmitter containing original bases, etc.
            
        Returns:
            Dictionary with:
                - measured_bits: Raw measurement outcomes
                - bob_bases: Bob's chosen measurement bases
                - basis_matches: Boolean array of basis coincidences
                - physical_measurement: Before filtering (noise included)
        """
        num_pulses = len(detector_clicks)
        
        # Bob randomly selects a measurement basis for each pulse
        bob_bases = self.rng.integers(0, 2, size=num_pulses)
        
        # Check if Bob's basis matches Alice's preparation basis
        basis_matches = alice_data['bases'] == bob_bases
        
        # If basis matches, Bob measures the correct bit
        # If basis misses, the state collapses to a random 50/50 outcome
        random_bits = self.rng.integers(0, 2, size=num_pulses)
        physical_measurement = np.where(
            basis_matches,
            alice_data['redundant_bits'],  # Correct measurement
            random_bits                     # Random outcome on basis mismatch
        )
        
        # Only use measurements where detector registered a click
        measured_bits = np.where(detector_clicks, physical_measurement, random_bits)
        
        return {
            'measured_bits': measured_bits,
            'bob_bases': bob_bases,
            'basis_matches': basis_matches,
            'physical_measurement': physical_measurement,
            'detector_clicks': detector_clicks
        }
    
    def calculate_sifted_statistics(self, alice_data, measurement_data):
        """
        Compute statistics after sifting (filtering to matching bases).
        
        Args:
            alice_data: Transmitted data
            measurement_data: Measurement results
            
        Returns:
            Dictionary with sifted QBER and other metrics
        """
        # Only keep measurements where basis matched
        sifted_mask = measurement_data['basis_matches'] & measurement_data['detector_clicks']
        
        if np.sum(sifted_mask) == 0:
            return {'sifted_qber': 0.5, 'sifted_count': 0}
        
        # Count errors in sifted data
        transmitted_bits = alice_data['redundant_bits'][sifted_mask]
        received_bits = measurement_data['measured_bits'][sifted_mask]
        errors = np.sum(transmitted_bits != received_bits)
        
        sifted_qber = errors / len(received_bits)
        
        return {
            'sifted_qber': sifted_qber,
            'sifted_count': np.sum(sifted_mask),
            'sifted_errors': errors
        }
