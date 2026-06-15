"""
Quantum Decoherence Module.

Models loss of quantum coherence through polarization bit-flipping
(transition from pure to mixed states).
"""

import numpy as np


class QuantumDecoherence:
    """
    Simulates polarization errors from environmental decoherence.
    
    Represents the transition of quantum states from pure to mixed states
    due to unwanted interactions with the environment (air molecules, dust, etc.).
    """
    
    def __init__(self, seed=None):
        """
        Initialize decoherence model.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.rng = np.random.default_rng(seed)
    
    def apply(self, channel_bits, flip_probability=0.02):
        """
        Apply stochastic bit-flip errors due to polarization decoherence.
        
        Simulates a depolarizing channel where the quantum state partially collapses,
        causing random bit flips in the polarization encoding.
        
        Args:
            channel_bits: Array of polarization bits being transmitted
            flip_probability: Probability each bit flips due to decoherence
                             - 0.01: Excellent conditions (1% error)
                             - 0.02: Good conditions (2% error) - typical FSO
                             - 0.05: Moderate conditions (5% error)
                             - 0.10: Poor conditions (10% error)
            
        Returns:
            decohered_bits: Bit array after decoherence
            decoherence_stats: Detailed error statistics
        """
        num_bits = len(channel_bits)
        
        # Stochastic flip mask: each bit independently flips with given probability
        flip_mask = self.rng.random(num_bits) < flip_probability
        
        # Apply flips: if flip_mask is True, invert bit (1-bit)
        decohered_bits = np.where(flip_mask, 1 - channel_bits, channel_bits)
        
        decoherence_stats = {
            'flip_probability': flip_probability,
            'total_flips': np.sum(flip_mask),
            'actual_flip_rate': np.sum(flip_mask) / num_bits if num_bits > 0 else 0,
            'bits_flipped_to_0': np.sum((channel_bits == 1) & flip_mask),
            'bits_flipped_to_1': np.sum((channel_bits == 0) & flip_mask)
        }
        
        return decohered_bits, decoherence_stats
