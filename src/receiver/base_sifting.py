"""
Base Sifting Module for Bob's Receiver.

Filters transmissions to only those with matching measurement bases and validates 
Decoy State security against Eve's attacks.
"""

import numpy as np


class BaseSifter:
    """
    Sift quantum transmissions to extract sifted key and validate decoy states.
    
    The sifting process:
    1. Keep only measurements where Alice's and Bob's bases matched
    2. Separate Signal, Decoy, and Vacuum pulses
    3. Calculate yield (detection rate) per pulse type
    4. Estimate eavesdropping from yield anomalies
    """
    
    def __init__(self):
        """Initialize the base sifter."""
        pass
    
    def sift_by_basis(self, alice_data, measurement_data):
        """
        Extract measurements where bases coincided.
        
        Args:
            alice_data: Transmitted data from Alice
            measurement_data: Measurement results from Bob
            
        Returns:
            Dictionary with sifted data separated by pulse type
        """
        # Create boolean mask for valid sifting conditions:
        # - Basis must match
        # - Detector must have clicked
        # - Must be a Signal pulse (for keying)
        valid_signal = (
            measurement_data['basis_matches'] &
            measurement_data['detector_clicks'] &
            (alice_data['pulse_types'] == 'Signal')
        )
        
        sifted_bits = measurement_data['measured_bits'][valid_signal]
        sifted_count = np.sum(valid_signal)
        
        return {
            'sifted_bits': sifted_bits,
            'sifted_count': sifted_count,
            'valid_mask': valid_signal
        }
    
    def analyze_decoy_yield(self, alice_data, measurement_data, detector_efficiency, dark_count_prob):
        """
        Analyze yield (detection rate) to validate Decoy State security.
        
        Compares actual measured yield against theoretical predictions.
        Large deviations indicate possible eavesdropping.
        
        Args:
            alice_data: Transmitted data
            measurement_data: Measurement results
            detector_efficiency: Bob's detector quantum efficiency
            dark_count_prob: Thermal noise probability
            
        Returns:
            Dictionary with measured and theoretical yields
        """
        num_pulses = len(measurement_data['detector_clicks'])
        
        # Separate pulse types that produced clicks
        signal_clicks = (
            measurement_data['detector_clicks'] &
            (alice_data['pulse_types'] == 'Signal')
        )
        decoy_clicks = (
            measurement_data['detector_clicks'] &
            (alice_data['pulse_types'] == 'Decoy')
        )
        
        # Count totals
        num_signal_sent = np.sum(alice_data['pulse_types'] == 'Signal')
        num_decoy_sent = np.sum(alice_data['pulse_types'] == 'Decoy')
        
        num_signal_clicks = np.sum(signal_clicks)
        num_decoy_clicks = np.sum(decoy_clicks)
        
        # Actual measured yield
        actual_signal_yield = num_signal_clicks / num_signal_sent if num_signal_sent > 0 else 0
        actual_decoy_yield = num_decoy_clicks / num_decoy_sent if num_decoy_sent > 0 else 0
        
        # Theoretical yield (detector + noise model)
        eta = detector_efficiency
        pd = dark_count_prob
        mu_signal = np.mean(alice_data['photon_counts'][alice_data['pulse_types'] == 'Signal'])
        mu_decoy = np.mean(alice_data['photon_counts'][alice_data['pulse_types'] == 'Decoy'])
        
        # Formula: Y = pd + (1-pd)(1 - e^(-η*μ))
        theo_signal_yield = pd + (1 - pd) * (1 - np.exp(-eta * mu_signal))
        theo_decoy_yield = pd + (1 - pd) * (1 - np.exp(-eta * mu_decoy))
        
        # Ratio is useful for detecting intensity attacks
        actual_ratio = actual_signal_yield / actual_decoy_yield if actual_decoy_yield > 0 else 0
        theo_ratio = theo_signal_yield / theo_decoy_yield if theo_decoy_yield > 0 else 0
        
        return {
            'actual_signal_yield': actual_signal_yield,
            'actual_decoy_yield': actual_decoy_yield,
            'actual_ratio': actual_ratio,
            'theo_signal_yield': theo_signal_yield,
            'theo_decoy_yield': theo_decoy_yield,
            'theo_ratio': theo_ratio,
            'signal_clicks': num_signal_clicks,
            'decoy_clicks': num_decoy_clicks
        }
