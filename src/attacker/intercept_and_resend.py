"""
Intercept-and-Resend Attack Module.

Models Eve's active attack where she intercepts, measures, and retransmits photons.
"""

import numpy as np


class SimpleInterceptAndResend:
    """
    Simulates Eve's Intercept-and-Resend (Capture-and-Retransmit) attack.
    
    Eve intercepts a fraction of the beam, measures it in random bases,
    and resends her measurement results to Bob.
    """
    
    def __init__(self, seed=None):
        """
        Initialize Eve's intercept-and-resend attack model.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.rng = np.random.default_rng(seed)
    
    def attack(self, channel_photons, alice_bits, interception_fraction=0.5):
        """
        Perform intercept-and-resend attack.
        
        Eve's strategy:
        1. Intercept fraction of the beam
        2. Measure in random basis (no knowledge of Alice's basis)
        3. Resend her measurement results
        
        This attack introduces:
        - Errors when Eve guesses wrong basis (~25% bit errors)
        - Reduced photon count (Eve uses her own weak laser ~μ=0.5)
        - Detectable via QBER and yield analysis
        
        Args:
            channel_photons: Original photon counts
            alice_bits: Original bit values
            interception_fraction: Fraction of beam Eve captures (0.0 to 1.0)
            
        Returns:
            channel_photons_after_eve: Modified photon count for Bob
            channel_bits_after_eve: Modified bits (Eve's resent values)
            eve_attack_stats: Attack statistics
        """
        num_pulses = len(channel_photons)
        
        # Eve randomly selects which pulses to intercept
        intercepted_mask = self.rng.random(num_pulses) < interception_fraction
        
        # Eve randomly selects bases (she knows nothing about Alice's choice)
        eve_bases = self.rng.integers(0, 2, size=num_pulses)
        
        # Eve's measurement outcomes (assuming perfect detectors)
        # ~25% error rate introduced (50% basis mismatch × 50% random outcome)
        eve_errors = self.rng.random(num_pulses) < 0.25
        eve_measured_bits = np.where(eve_errors, 1 - alice_bits, alice_bits)
        
        # Channel bits: Alice's original for non-intercepted, Eve's for intercepted
        channel_bits_after_eve = np.where(intercepted_mask, eve_measured_bits, alice_bits)
        
        # Eve retransmits with her own weak laser (μ ≈ 0.5)
        eve_mu = 0.5
        eve_photons = self.rng.poisson(lam=eve_mu, size=num_pulses)
        
        # Final channel: mix of original and Eve's retransmitted photons
        channel_photons_after_eve = np.where(intercepted_mask, eve_photons, channel_photons)
        
        eve_attack_stats = {
            'interception_fraction': interception_fraction,
            'pulses_intercepted': np.sum(intercepted_mask),
            'eve_introduced_errors': np.sum(eve_errors),
            'eve_mu_resend': eve_mu,
            'eve_photons_total': np.sum(eve_photons)
        }
        
        return channel_photons_after_eve, channel_bits_after_eve, eve_attack_stats
