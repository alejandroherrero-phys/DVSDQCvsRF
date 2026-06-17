import numpy as np
from src.Transmitter import Transmitter
from src.Channel import Channel
from src.Receiver import Receiver

def run_single_simulation(tx_params, ch_params, rx_params, pulse_frequency=1e9):
    """
    Executes a single pass of the FSO-QKD simulation pipeline.
    
    Parameters:
    - tx_params (dict): Sub-parameters for the Transmitter initialization.
    - ch_params (dict): Sub-parameters for the Channel initialization.
    - rx_params (dict): Sub-parameters for the Receiver initialization.
    - pulse_frequency (float): Clock rate of the transmitter in Hz.
    
    Returns:
    - dict: Performance metrics of the specific simulation run.
    """
    # 1. Component initialization
    tx = Transmitter(**tx_params)
    ch = Channel(**ch_params)
    rx = Receiver(**rx_params)
    
    # 2. Execution flow
    bitstream = tx.generate_bits()
    state_array, tx_bases = tx.state_mapping(bitstream)
    pulses_array = tx.poisson_emition(state_array)
    
    attenuated_pulses = ch.transmit(pulses_array)
    
    measurements = rx.measure(attenuated_pulses)
    recovered_bits, stats = rx.classic_communication(measurements, tx_bases)
    
    # 3. Metrics calculation
    original_bits = np.array(bitstream)
    recovered_array = np.array(recovered_bits)
    
    # Bit Error Rate (BER)
    errors = np.sum(original_bits != recovered_array)
    ber = errors / len(original_bits) if len(original_bits) > 0 else 1.0
    
    # Arrival Probabilities and Ratio
    prob_sig = stats.get('prob_signal_arrival', 0.0)
    prob_dec = stats.get('prob_decoy_arrival', 0.0)
    arrival_ratio = (prob_dec / prob_sig) if prob_sig > 0 else 0.0
    
    # Bitrate (bps) based on simulation time duration
    total_pulses = len(state_array)
    total_time_seconds = total_pulses / pulse_frequency
    bitrate_bps = len(recovered_bits) / total_time_seconds if total_time_seconds > 0 else 0.0
    
    return {
        'BER': ber,
        'Bitrate_bps': bitrate_bps,
        'Arrival_Ratio': arrival_ratio,
        'Total_Errors': errors,
        'prob_signal_arrival': prob_sig,
        'prob_decoy_arrival': prob_dec
    }
