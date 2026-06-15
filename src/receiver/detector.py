"""
Bob's Single-Photon Detector Module.

Models Silicon Avalanche Photodiode (Si-APD) behavior including quantum efficiency
and dark count (thermal noise) effects.
"""

import numpy as np


class SinglePhotonDetector:
    """
    Simulates Bob's detector array behavior.
    
    Handles photon survival through detector efficiency and injects dark counts
    from thermal noise.
    """
    
    def __init__(self, efficiency=0.4, dark_count_prob=1e-5, seed=None):
        """
        Initialize detector parameters.
        
        Args:
            efficiency: Quantum efficiency (probability photon triggers detector)
            dark_count_prob: Dark count rate (thermal noise probability per pulse)
            seed: Random seed for reproducibility
        """
        self.efficiency = efficiency
        self.dark_count_prob = dark_count_prob
        self.rng = np.random.default_rng(seed)
    
    def detect(self, channel_photons):
        """
        Simulate photon detection with realistic imperfections.
        
        Args:
            channel_photons: Photon count array entering the detector
            
        Returns:
            clicks: Boolean array indicating detection events
        """
        num_pulses = len(channel_photons)
        
        # Quantum efficiency: not all photons produce a detection event
        surviving_photons = self.rng.binomial(channel_photons, self.efficiency)
        
        # Photon produces a click (at least one detected photon)
        true_clicks = surviving_photons > 0
        
        # Dark counts: thermal noise produces false clicks
        dark_clicks = self.rng.random(num_pulses) < self.dark_count_prob
        
        # Final detection: real photon click OR thermal noise click
        final_clicks = true_clicks | dark_clicks
        
        return final_clicks, surviving_photons
    
    def get_detection_probability(self, mean_photon_number):
        """
        Calculate theoretical detection probability for a given mean photon number.
        
        Useful for comparing actual performance against theory.
        
        Args:
            mean_photon_number: Mean photons per pulse (mu parameter)
            
        Returns:
            Theoretical detection probability
        """
        # P(detect) = P(dark count) + P(no dark) × P(at least one photon survives)
        # = pd + (1-pd) × (1 - e^(-η×μ))
        pd = self.dark_count_prob
        eta = self.efficiency
        mu = mean_photon_number
        
        prob_detect = pd + (1 - pd) * (1 - np.exp(-eta * mu))
        return prob_detect
