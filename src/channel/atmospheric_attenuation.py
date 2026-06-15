"""
Atmospheric Attenuation Module.

Models photon absorption and scattering due to aerosols in the atmosphere,
following the Beer-Lambert attenuation law.
"""

import numpy as np


class AtmosphericAttenuation:
    """
    Simulates atmospheric absorption (smog, haze) affecting Free Space Optical links.
    
    The attenuation follows exponential decay based on visibility conditions.
    """
    
    def __init__(self, seed=None):
        """
        Initialize atmospheric attenuation model.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.rng = np.random.default_rng(seed)
    
    def apply(self, channel_photons, distance_m=450.0, alpha_attenuation=1.5):
        """
        Apply atmospheric absorption to photon counts.
        
        Uses Beer-Lambert law: T_atm = exp(-α × d)
        where:
            - α: attenuation coefficient (km^-1)
            - d: distance in km
            - T_atm: transmission (fraction surviving)
        
        Args:
            channel_photons: Photon count array
            distance_m: Transmission distance in meters
            alpha_attenuation: Atmospheric coefficient (km^-1)
                              - 0.1: Excellent visibility (clear sky)
                              - 0.5: Good visibility (rural)
                              - 1.5: Moderate (urban smog)
                              - 4.0: Poor (heavy smog)
            
        Returns:
            surviving_photons: Photon count after attenuation
            attenuation_stats: Dictionary with transmission metrics
        """
        distance_km = distance_m / 1000.0
        
        # Beer-Lambert: T = e^(-α*d)
        transmission = np.exp(-alpha_attenuation * distance_km)
        
        # Apply attenuation as probabilistic survival
        surviving_photons = self.rng.binomial(channel_photons, transmission)
        
        stats = {
            'alpha_coefficient': alpha_attenuation,
            'distance_km': distance_km,
            'transmission_probability': transmission,
            'attenuation_db': -10 * np.log10(transmission) if transmission > 0 else np.inf,
            'photons_input': np.sum(channel_photons),
            'photons_output': np.sum(surviving_photons),
            'mean_transmission': np.mean([transmission])  # For consistency
        }
        
        return surviving_photons, stats
