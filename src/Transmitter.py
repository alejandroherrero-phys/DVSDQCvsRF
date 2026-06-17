import numpy as np

class Transmitter:
    def __init__(self, n_bits=10000, repetition_factor=15, mu_signal=0.8, mu_decoy=0.1, use_decoy=True, ratio_signal_pulses=0.8, seed=42):
        
        self.n_bits = n_bits
        self.repetition_factor = repetition_factor
        self.mu_signal = mu_signal
        self.use_decoy = use_decoy
        self.mu_decoy = mu_decoy
        self.ratio_signal_pulses = ratio_signal_pulses 
        self.seed = seed

        
        self.rng = np.random.default_rng(self.seed)
        
        self.polarization_map = {
            (0, 0): 'H', (1, 0): 'V',
            (0, 1): 'D', (1, 1): 'A'
        }
    
    def generate_bits(self):
        """Generates the original logical bitstream."""
        bitstream = self.rng.integers(0, 2, size=self.n_bits)
        return bitstream
    
    def state_mapping(self, bitstream): 
        """
        Expands the bitstream according to the repetition factor, generates 
        independent bases for each pulse, and maps them to quantum states.
        """
        repeated_bits = np.repeat(bitstream, self.repetition_factor)
        
        n_photons = len(repeated_bits)
        bases = self.rng.integers(0, 2, size=n_photons)
        
        states = []
        for bit, basis in zip(repeated_bits, bases):
            polarization = self.polarization_map[(bit, basis)]
            states.append(polarization)
            
        return np.array(states),bases
    
    def poisson_emition(self, state_array): 
        """Emits pulses calculating the number of photons using Poisson statistics."""
        n_pulses = len(state_array)
        
        if self.use_decoy:
            is_signal = self.rng.random(n_pulses) < self.ratio_signal_pulses 
            mu_array = np.where(is_signal, self.mu_signal, self.mu_decoy)
        else:
            is_signal = np.ones(n_pulses, dtype=bool)
            mu_array = np.full(n_pulses, self.mu_signal)
            
        photons = self.rng.poisson(mu_array)
        
        pulses_array = []
        for i in range(n_pulses):
            pulses_array.append({
                'photons': photons[i],
                'polarization': state_array[i],
                'is_signal': is_signal[i]
            })
            
        return pulses_array