"""
Geometric Loss and Optical Coupling Module.

Models beam divergence, receiver aperture mismatch, and coupling inefficiencies
in free-space optical links.
"""

import numpy as np


class GeometricAndCouplingLoss:
    """
    Simulates geometric path loss and optical coupling imperfections.
    
    Accounts for:
    1. Beam divergence (Rayleigh range calculation)
    2. Receiver aperture mismatch
    3. Optical coupling and fiber injection losses
    """
    
    def __init__(self, seed=None):
        """
        Initialize geometric loss model.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.rng = np.random.default_rng(seed)
    
    def apply(self, channel_photons, distance_m=450.0, wavelength=850e-9,
              transmit_aperture=0.1, receiver_aperture=0.1, coupling_loss_db=3.0):
        """
        Apply geometric and coupling losses to photon counts.
        
        Args:
            channel_photons: Photon count array
            distance_m: Transmission distance in meters
            wavelength: Laser wavelength in meters (default: 850nm, typical for FSO)
            transmit_aperture: Transmitter aperture diameter in meters
            receiver_aperture: Receiver aperture diameter in meters
            coupling_loss_db: Optical coupling loss in decibels
                             (fiber injection, lenses, alignments)
            
        Returns:
            surviving_photons: Photon count after geometric/coupling losses
            loss_stats: Dictionary with detailed loss analysis
        """
        # Calculate geometric transmission via beam divergence
        # Rayleigh range: z_R = π × w₀² / λ
        # where w₀ is beam waist (~ aperture/2)
        
        beam_waist = transmit_aperture / 2.0
        z_rayleigh = (np.pi * beam_waist ** 2) / wavelength
        
        # Beam radius at receiver: w(z) = w₀ × √(1 + (z/z_R)²)
        beam_radius_at_receiver = transmit_aperture * np.sqrt(1 + (distance_m / z_rayleigh) ** 2)
        
        # Geometric transmission depends on beam vs aperture overlap
        if beam_radius_at_receiver > receiver_aperture:
            # Beam larger than receiver: partial collection
            t_geometric = (receiver_aperture / beam_radius_at_receiver) ** 2
        else:
            # Beam smaller than receiver: full collection
            t_geometric = 1.0
        
        # Convert coupling loss from dB to linear transmission
        # P_out = P_in × 10^(-L_db/10)
        t_coupling = 10 ** (-coupling_loss_db / 10.0)
        
        # Total transmission
        total_transmission = t_geometric * t_coupling
        
        # Apply combined loss
        surviving_photons = self.rng.binomial(channel_photons, total_transmission)
        
        loss_stats = {
            'beam_radius_m': beam_radius_at_receiver,
            'receiver_aperture_m': receiver_aperture,
            'geometric_transmission': t_geometric,
            'coupling_loss_db': coupling_loss_db,
            'coupling_transmission': t_coupling,
            'total_transmission': total_transmission,
            'total_loss_db': -10 * np.log10(total_transmission) if total_transmission > 0 else np.inf,
            'photons_input': np.sum(channel_photons),
            'photons_output': np.sum(surviving_photons)
        }
        
        return surviving_photons, loss_stats
