"""
Alice's Quantum Transmitter Module.

Handles quantum state preparation and photonic pulse emission.
Implements BB84-like polarization encoding with optional signal and decoy pulses.
"""

import numpy as np


class PhotnicTransmitter:
    """Prepares and emits quantum states with optional redundancy and pulse classification."""
    
    def __init__(self, repetition_factor=15, mu_signal=0.8, mu_decoy=0.1,
                 ratio_signal_pulses=0.8, use_decoy_states=True, seed=42):
        """
        Initialize Alice's transmitter.
        
        Args:
            repetition_factor: Number of repetitions per logical bit
            mu_signal: Mean photon number for signal pulses (Poisson parameter)
            mu_decoy: Mean photon number for decoy pulses
            ratio_signal_pulses: Fraction of pulses that are signal (rest are decoy/vacuum)
            use_decoy_states: Enable decoy state protocol (disable for pure BB84)
            seed: Random seed for reproducibility
        """
        self.repetition_factor = repetition_factor
        self.mu_signal = mu_signal
        self.mu_decoy = mu_decoy
        self.ratio_signal_pulses = ratio_signal_pulses
        self.use_decoy_states = use_decoy_states
        
        # Polarization encoding map: (bit_value, basis) → polarization_state
        self.polarization_map = {
            (0, 0): 'H',  # Horizontal (Rectilinear basis, bit 0)
            (1, 0): 'V',  # Vertical   (Rectilinear basis, bit 1)
            (0, 1): 'D',  # Diagonal   (Diagonal basis, bit 0)
            (1, 1): 'A'   # Anti-diagonal (Diagonal basis, bit 1)
        }
        
        self.rng = np.random.default_rng(seed)
    
    def transmit(self, bitstream):
        """
        Prepare quantum states and emit photonic pulses.
        
        Args:
            bitstream: Array of logical bits to transmit
            
        Returns:
            Dictionary containing:
                - original_bits: Input bitstream
                - redundant_bits: Expanded bitstream with repetitions
                - bases: Random measurement bases chosen by Alice
                - states: Polarization states
                - pulse_types: Classification (Signal/Decoy/Vacuum or all 'Signal' if no decoy)
                - photon_counts: Poisson-distributed photon numbers
        """
        # Expand bitstream by repetition factor
        redundant_bits = np.repeat(bitstream, self.repetition_factor)
        num_pulses = len(redundant_bits)
        
        # Alice randomly chooses a basis for each pulse
        alice_bases = self.rng.integers(0, 2, size=num_pulses)
        
        # Encode bits into polarization states
        alice_states = np.array([
            self.polarization_map[(bit, base)]
            for bit, base in zip(redundant_bits, alice_bases)
        ])
        
        if self.use_decoy_states:
            # Classify pulses: Signal / Decoy / Vacuum
            # Remaining fraction split equally between Decoy and Vacuum
            pulse_types_prob = [
                self.ratio_signal_pulses,
                (1 - self.ratio_signal_pulses) / 2,
                (1 - self.ratio_signal_pulses) / 2
            ]
            pulse_types = self.rng.choice(
                ['Signal', 'Decoy', 'Vacuum'],
                size=num_pulses,
                p=pulse_types_prob
            )
            
            # Assign mean photon numbers based on pulse type
            mu_array = np.zeros(num_pulses)
            mu_array[pulse_types == 'Signal'] = self.mu_signal
            mu_array[pulse_types == 'Decoy'] = self.mu_decoy
            # Vacuum pulses have mu=0 (implicit)
        else:
            # Pure BB84: all pulses are signal type
            pulse_types = np.full(num_pulses, 'Signal', dtype=object)
            mu_array = np.full(num_pulses, self.mu_signal)
        
        # Sample photon counts from Poisson distribution
        photon_counts = self.rng.poisson(lam=mu_array)
        
        return {
            'original_bits': bitstream,
            'redundant_bits': redundant_bits,
            'bases': alice_bases,
            'states': alice_states,
            'pulse_types': pulse_types,
            'photon_counts': photon_counts
        }
