"""
Thermal Scintillation (Turbulence) Module.

Models beam intensity fluctuations caused by atmospheric refractive index variations
(thermal turbulence over hot surfaces like asphalt).
"""

import numpy as np


class ThermalScintillation:
    """
    Simulates log-normal fading due to turbulent atmosphere.
    
    Beam intensity varies randomly due to thermal gradients creating
    refractive index variations (most prominent over hot urban surfaces).
    """
    
    def __init__(self, seed=None):
        """
        Initialize scintillation model.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.rng = np.random.default_rng(seed)
    
    def apply(self, channel_photons, sigma_i_squared=0.1):
        """
        Apply log-normal fading (scintillation) to photon counts.
        
        Atmospheric turbulence causes per-pulse intensity variations.
        This is modeled as multiplicative noise following log-normal distribution.
        
        Args:
            channel_photons: Photon count array
            sigma_i_squared: Scintillation variance parameter
                            - 0.01: Very weak turbulence (weak scintillation regime)
                            - 0.1: Moderate turbulence (typical over asphalt)
                            - 0.5: Strong turbulence (severe conditions)
                            - 1.0: Very strong turbulence (extreme heat mirages)
            
        Returns:
            faded_photons: Photon count after scintillation
            scintillation_stats: Detailed fading statistics
        """
        num_pulses = len(channel_photons)
        
        # Log-normal fading uses parameters:
        # μ_L = -σ_I² / 2
        # σ_L = √(σ_I²)
        mu_log = -sigma_i_squared / 2.0
        sigma_log = np.sqrt(sigma_i_squared)
        
        # Generate log-normal random variables (one per pulse)
        # These represent per-pulse intensity multipliers
        scintillation_factors = self.rng.lognormal(mean=mu_log, sigma=sigma_log, size=num_pulses)
        
        # Apply multiplicative fading
        # Some pulses boosted (lucky), others attenuated (unlucky)
        faded_photons = self.rng.binomial(
            channel_photons,
            np.clip(scintillation_factors, 0.0, 1.0)  # Clip to [0,1] for probability
        )
        
        scintillation_stats = {
            'sigma_i_squared': sigma_i_squared,
            'mean_fading_factor': np.mean(scintillation_factors),
            'std_fading_factor': np.std(scintillation_factors),
            'min_fading_factor': np.min(scintillation_factors),
            'max_fading_factor': np.max(scintillation_factors),
            'photons_input': np.sum(channel_photons),
            'photons_output': np.sum(faded_photons),
            'boosted_pulses': np.sum(scintillation_factors > 1.0),
            'attenuated_pulses': np.sum(scintillation_factors < 1.0)
        }
        
        return faded_photons, scintillation_stats
