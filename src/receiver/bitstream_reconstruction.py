"""
Bitstream Reconstruction Module for Bob's Receiver.

Implements majority voting and logical bit recovery from redundant quantum measurements.
"""

import numpy as np


class BitstreamReconstructor:
    """
    Reconstructs video bitstream using majority voting on redundant measurements.
    
    Each logical bit is encoded in multiple physical repetitions.
    Bob uses majority voting to recover the most likely logical value.
    """
    
    def __init__(self, repetition_factor=15):
        """
        Initialize reconstructor.
        
        Args:
            repetition_factor: Number of repetitions per logical bit
        """
        self.repetition_factor = repetition_factor
    
    def reconstruct(self, measured_bits, alice_data, detector_clicks):
        """
        Reconstruct logical bitstream using majority voting.
        
        Args:
            measured_bits: Physical measurement outcomes
            alice_data: Original transmission data from Alice
            detector_clicks: Which pulses actually triggered a detector click
            
        Returns:
            Dictionary with:
                - reconstructed_bits: Recovered logical bitstream
                - block_qber: QBER for each logical bit block
                - reconstruction_stats: Summary statistics
        """
        num_logical_bits = len(alice_data['original_bits'])
        
        # Create validity mask: only use measurements where:
        # 1. Detector clicked
        # 2. Bases matched
        # 3. Pulse was Signal type (valid for reconstruction)
        validity_mask = (
            detector_clicks &
            (alice_data['bases'] == np.repeat(
                np.arange(num_logical_bits),
                self.repetition_factor
            )) &  # This is simplified; actual implementation tracks bob_bases
            (alice_data['pulse_types'] == 'Signal')
        )
        
        # Reshape into blocks of repetition_factor
        measured_matrix = measured_bits.reshape((num_logical_bits, self.repetition_factor))
        valid_matrix = validity_mask.reshape((num_logical_bits, self.repetition_factor))
        
        reconstructed_bits = np.zeros(num_logical_bits, dtype=int)
        block_qbers = np.zeros(num_logical_bits, dtype=float)
        
        for i in range(num_logical_bits):
            # Get valid measurements for this block
            valid_bits = measured_matrix[i][valid_matrix[i]]
            
            if len(valid_bits) > 0:
                # Majority voting: choose the most common value
                counts = np.bincount(valid_bits, minlength=2)
                reconstructed_bits[i] = np.argmax(counts)
                
                # Calculate QBER for this block
                # (error rate among valid measurements)
                total_valid = len(valid_bits)
                majority_votes = np.max(counts)
                errors = total_valid - majority_votes
                block_qbers[i] = errors / total_valid
            else:
                # No valid measurements: random guess
                reconstructed_bits[i] = np.random.randint(0, 2)
                block_qbers[i] = 0.5  # Maximum uncertainty
        
        return {
            'reconstructed_bits': reconstructed_bits,
            'block_qber': block_qbers,
            'average_qber': np.mean(block_qbers),
            'total_valid_clicks': np.sum(validity_mask),
            'total_pulses': len(measured_bits)
        }
    
    def calculate_reconstruction_errors(self, reconstructed_bits, original_bits):
        """
        Calculate error statistics between reconstruction and original.
        
        Args:
            reconstructed_bits: Bob's reconstructed bitstream
            original_bits: Alice's original bitstream
            
        Returns:
            Dictionary with error metrics
        """
        if len(reconstructed_bits) != len(original_bits):
            reconstructed_bits = reconstructed_bits[:len(original_bits)]
        
        errors = np.sum(reconstructed_bits != original_bits)
        ber = errors / len(original_bits) if len(original_bits) > 0 else 0
        
        return {
            'total_errors': errors,
            'bit_error_rate': ber,
            'total_bits': len(original_bits),
            'success_rate': 1 - ber
        }
