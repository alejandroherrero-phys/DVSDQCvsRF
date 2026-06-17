import numpy as np

class Channel:
    def __init__(self, distance=450.0, wavelength=850e-9, transmit_aperture=0.1, 
                 receiver_aperture=0.1, coupling_loss_db=3.0, alpha_att=1.5, 
                 bit_error_prob=0.01, toggle_geometric=True, 
                 toggle_atmospheric=True, toggle_decoherence=True, seed=42):
        
        self.distance = distance
        self.wavelength = wavelength
        self.transmit_aperture = transmit_aperture
        self.receiver_aperture = receiver_aperture
        self.coupling_loss_db = coupling_loss_db
        self.alpha_att = alpha_att
        self.bit_error_prob = bit_error_prob
        
        self.toggle_geometric = toggle_geometric
        self.toggle_atmospheric = toggle_atmospheric
        self.toggle_decoherence = toggle_decoherence
        self.seed = seed
        
        self.rng = np.random.default_rng(self.seed)
        
        # Mapping for decoherence bit flips
        self.polarization_flip = {
            'H': 'V', 'V': 'H',
            'D': 'A', 'A': 'D'
        }

    def _calculate_transmittance(self):
        """Calculates the total transmission probability based on active toggles."""
        t_total = 1.0
        
        # Base coupling loss (assumed constant if present)
        t_total *= 10 ** (-self.coupling_loss_db / 10)
        
        if self.toggle_atmospheric:
            # alpha_att is in dB/km, distance is in meters
            loss_atm_db = self.alpha_att * (self.distance / 1000.0)
            t_total *= 10 ** (-loss_atm_db / 10)
            
        if self.toggle_geometric:
            # Gaussian beam divergence approximation
            w_0 = self.transmit_aperture / 2.0
            r_rx = self.receiver_aperture / 2.0
            
            divergence_angle = self.wavelength / (np.pi * w_0)
            w_z = w_0 + (divergence_angle * self.distance)
            
            t_geo = 1 - np.exp(-2 * (r_rx**2) / (w_z**2))
            t_total *= t_geo
            
        return t_total

    def transmit(self, pulses_array):
        """
        Passes the emitted pulses through the optical channel, applying 
        attenuation (photon loss) and decoherence (polarization alteration).
        """
        transmittance = self._calculate_transmittance()
        attenuated_pulses = []
        
        for pulse in pulses_array:
            initial_photons = pulse['photons']
            current_polarization = pulse['polarization']
            
            # 1. Attenuation: Surviving photons follow a Binomial distribution
            surviving_photons = 0
            if initial_photons > 0:
                surviving_photons = self.rng.binomial(initial_photons, transmittance)
            
            # 2. Decoherence: Polarization flip based on quantum bit error probability
            if self.toggle_decoherence and surviving_photons > 0:
                # Calculate if a phase error occurs
                if self.rng.random() < self.bit_error_prob:
                    current_polarization = self.polarization_flip[current_polarization]
            
            # Append modified pulse dictionary
            attenuated_pulses.append({
                'photons': surviving_photons,
                'polarization': current_polarization,
                'is_signal': pulse['is_signal']
            })
            
        return attenuated_pulses