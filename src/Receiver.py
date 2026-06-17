import numpy as np
from collections import Counter

class Receiver:
    def __init__(self, efficiency=0.8, dark_count_prob=1e-5, toggle_dark_counts=True, 
                 toggle_sifting=True, repetition_factor=15, seed=42):
        self.efficiency = efficiency
        self.dark_count_prob = dark_count_prob
        self.toggle_dark_counts = toggle_dark_counts
        
        # New classical communication toggles and parameters
        self.toggle_sifting = toggle_sifting
        self.repetition_factor = repetition_factor
        
        self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        
        self.state_to_basis_bit = {
            'H': (0, 0), 'V': (0, 1),
            'D': (1, 0), 'A': (1, 1)
        }
        
    def measure(self, attenuated_pulses):
        """
        Processes incoming pulses by randomly selecting a measurement basis.
        Applies detector efficiency and simulates dark counts.
        """
        measurements = []
        for pulse in attenuated_pulses:
            rx_basis = self.rng.integers(0, 2)
            photons = pulse['photons']
            polarization = pulse['polarization']
            
            click = False
            is_dark_count = False
            
            if photons > 0:
                if self.rng.random() < self.efficiency:
                    click = True
            else:
                if self.toggle_dark_counts and self.rng.random() < self.dark_count_prob:
                    click = True
                    is_dark_count = True
                    
            if not click:
                measurements.append({
                    'click': False,
                    'measured_bit': None,
                    'rx_basis': rx_basis,
                    'is_signal': pulse['is_signal']
                })
                continue
                
            if is_dark_count:
                measured_bit = self.rng.integers(0, 2)
            else:
                tx_basis, tx_bit = self.state_to_basis_bit[polarization]
                if rx_basis == tx_basis:
                    measured_bit = tx_bit
                else:
                    measured_bit = self.rng.integers(0, 2)
                    
            measurements.append({
                'click': True,
                'measured_bit': measured_bit,
                'rx_basis': rx_basis,
                'is_signal': pulse['is_signal']
            })
            
        return measurements

    def classic_communication(self, measurements, tx_bases):
        """
        Simulates the classical communication channel.
        1. Calculates arrival probabilities for signal and decoy states.
        2. Performs basis sifting if toggled.
        3. Recovers the final bitstream via majority voting within repetition blocks.
           If a block is completely lost, a random bit is assigned to maintain length.
        """
        # 1. Decoy State Analysis (Arrival Probabilities)
        total_signal = 0
        total_decoy = 0
        clicks_signal = 0
        clicks_decoy = 0
        
        for m in measurements:
            if m['is_signal']:
                total_signal += 1
                if m['click']:
                    clicks_signal += 1
            else:
                total_decoy += 1
                if m['click']:
                    clicks_decoy += 1
                    
        prob_signal_arrival = clicks_signal / total_signal if total_signal > 0 else 0.0
        prob_decoy_arrival = clicks_decoy / total_decoy if total_decoy > 0 else 0.0
        
        stats = {
            'prob_signal_arrival': prob_signal_arrival,
            'prob_decoy_arrival': prob_decoy_arrival
        }
        
        # 2 & 3. Basis Sifting and Majority Voting
        recovered_bits = []
        n_blocks = len(measurements) // self.repetition_factor
        
        for i in range(n_blocks):
            start_idx = i * self.repetition_factor
            end_idx = start_idx + self.repetition_factor
            
            block_measurements = measurements[start_idx:end_idx]
            block_tx_bases = tx_bases[start_idx:end_idx]
            
            valid_bits = []
            
            # Evaluate each pulse in the repetition block
            for m, tx_basis in zip(block_measurements, block_tx_bases):
                if not m['click']:
                    continue # Discard lost photons
                    
                if self.toggle_sifting:
                    if m['rx_basis'] == tx_basis:
                        valid_bits.append(m['measured_bit'])
                else:
                    valid_bits.append(m['measured_bit'])
                    
            # Majority voting resolution
            if valid_bits:
                counts = Counter(valid_bits)
                # Handle tie-breakers via random assignment
                if len(counts) == 2 and counts[0] == counts[1]:
                    final_bit = int(self.rng.integers(0, 2))
                else:
                    # Select the most common bit
                    final_bit = counts.most_common(1)[0][0]
                recovered_bits.append(final_bit)
            else:
                # Total block loss (no photons survived or passed sifting)
                # A random bit is generated to maintain array parity
                recovered_bits.append(int(self.rng.integers(0, 2)))
                
        return recovered_bits, stats