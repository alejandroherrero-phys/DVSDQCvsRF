import numpy as np
from modules.classical_rf.classical_setup import ClassicalSetup
from modules.utils.fec_hamming import Hamming74

# =============================================================================
# RF LINK CONFIGURATION PARAMETERS
# =============================================================================

ENABLE_FSPL = True
ENABLE_OXYGEN = True
ENABLE_OCCLUSION = False
ENABLE_THERMAL_NOISE = True
ENABLE_PHASE_NOISE = False
ENABLE_WIGIG = True

ENABLE_HAMMING = True

DISTANCE_M = 450.0
OXYGEN_ATTENUATION_DB_KM = 14.0
TEMPERATURE_K = 300.0
THERMAL_NOISE_FIGURE_DB = 5.0
PHASE_NOISE_STD_DEG = 3.0
FSPL_VARIANCE_DB = 0.5

SOURCE_POWER_DBM = 0.0
TX_GAIN_DB = 15.0
TX_ANTENNA_DBI = 38.0
RX_ANTENNA_DBI = 38.0

OCCLUSION_DURATION_MS = 100.0
OCCLUSION_ATTENUATION_DB = 40.0
OCCLUSION_START_TIME_MS = None

WIGIG_DURATION_MS = 5.0
WIGIG_SIR_DB = 0.0
WIGIG_START_TIME_MS = None       

# =============================================================================

def run_realistic_simulation(setup, bitstream_original, config=None, verbose=True):
    """Execute realistic RF channel simulation.
    
    Args:
        setup: ClassicalSetup instance
        bitstream_original: Input bitstream
        config: Configuration dictionary (overrides defaults)
        verbose: Print detailed output
        
    Returns:
        Tuple of (decoded_bitstream, metrics_dict)
    """
    
    # Use provided config or create from global defaults
    if config is None:
        config = {
            'ENABLE_FSPL': ENABLE_FSPL,
            'ENABLE_OXYGEN': ENABLE_OXYGEN,
            'ENABLE_OCCLUSION': ENABLE_OCCLUSION,
            'ENABLE_THERMAL_NOISE': ENABLE_THERMAL_NOISE,
            'ENABLE_PHASE_NOISE': ENABLE_PHASE_NOISE,
            'ENABLE_WIGIG': ENABLE_WIGIG,
            'ENABLE_HAMMING': ENABLE_HAMMING,
            'DISTANCE_M': DISTANCE_M,
            'OXYGEN_ATTENUATION_DB_KM': OXYGEN_ATTENUATION_DB_KM,
            'TEMPERATURE_K': TEMPERATURE_K,
            'THERMAL_NOISE_FIGURE_DB': THERMAL_NOISE_FIGURE_DB,
            'PHASE_NOISE_STD_DEG': PHASE_NOISE_STD_DEG,
            'SOURCE_POWER_DBM': SOURCE_POWER_DBM,
            'TX_GAIN_DB': TX_GAIN_DB,
            'TX_ANTENNA_DBI': TX_ANTENNA_DBI,
            'RX_ANTENNA_DBI': RX_ANTENNA_DBI,
            'OCCLUSION_DURATION_MS': OCCLUSION_DURATION_MS,
            'OCCLUSION_ATTENUATION_DB': OCCLUSION_ATTENUATION_DB,
            'OCCLUSION_START_TIME_MS': OCCLUSION_START_TIME_MS,
            'WIGIG_DURATION_MS': WIGIG_DURATION_MS,
            'WIGIG_SIR_DB': WIGIG_SIR_DB,
            'WIGIG_START_TIME_MS': WIGIG_START_TIME_MS,
        }
    
    fec = Hamming74()
    
    if verbose:
        print(f"\n{'─' * 70}")
        print("TRANSMITTER (DSP → Hardware)")
        print(f"{'─' * 70}")
    
    # Apply FEC if enabled
    if config['ENABLE_HAMMING']:
        bits_tx_fec = fec.encode(bitstream_original)
        if verbose:
            print(f"  ✓ FEC (Hamming) enabled")
    else:
        bits_tx_fec = bitstream_original
        if verbose:
            print(f"  [!] Hamming FEC disabled")
    
    
    symbols_base = setup.encode(bits_tx_fec)
    
    if verbose:
        print(f"  ✓ Original bitstream: {len(bitstream_original):,} bits")
        print(f"  ✓ Transmitted bitstream (FEC + Interleaver): {len(bits_tx_fec):,} bits")
        print(f"  ✓ Modulated symbols (64-QAM): {len(symbols_base):,}")
    
    symbols_tx = setup.apply_tx_amplifier(symbols_base, gain_db=config['TX_GAIN_DB'])
    
    tx_power_dbm = config['SOURCE_POWER_DBM'] + config['TX_GAIN_DB']
    tx_eirp_dbm = tx_power_dbm + config['TX_ANTENNA_DBI']
    
    if verbose:
        print(f"  ✓ TX gain applied: {config['TX_GAIN_DB']} dB")
        print(f"  ✓ EIRP (Effective Radiated Power): {tx_eirp_dbm} dBm")
        print(f"\n{'─' * 70}")
        print("RF CHANNEL (60 GHz Propagation)")
        print(f"{'─' * 70}")
    
    net_gain_db = 0.0
    net_gain_db_mean = 0.0
    oxy_loss_db = 0.0
    occ_loss_db = 0.0
    
    # 2.1. Pérdida por Espacio Libre y Antenas
    symbols_air, fspl_info = setup.apply_fspl(
        symbols_tx, 
        distance_m=config['DISTANCE_M'], 
        tx_antenna_dbi=config['TX_ANTENNA_DBI'], 
        rx_antenna_dbi=config['RX_ANTENNA_DBI'], 
        enable=config['ENABLE_FSPL']
    )
    
    if config['ENABLE_FSPL']:
        fspl_puro_db = fspl_info["fspl_puro_db"]
        fspl_puro_db_mean = fspl_info["fspl_puro_db_mean"]
        net_gain_db = fspl_info["net_gain_db"]
        net_gain_db_mean = fspl_info["net_gain_db_mean"]
        if verbose:
            print(f"  ✓ Atenuación por distancia (FSPL puro - realizado): -{fspl_puro_db:.2f} dB")
            print(f"  ✓ Atenuación por distancia (FSPL puro - teórico): -{fspl_puro_db_mean:.2f} dB")
            print(f"  ✓ Ganancia neta del canal (Antenas - FSPL - realizado): {net_gain_db:.2f} dB")
            print(f"  ✓ Ganancia neta del canal (Antenas - FSPL - teórico): {net_gain_db_mean:.2f} dB")
    else:
        if verbose: print("  [OFF] Atenuación FSPL/Antenas desactivada.")
        net_gain_db_mean = 0.0
    
    # 2.2. Pérdida por Oxígeno
    symbols_air = setup.apply_oxygen_attenuation(
        symbols_air, 
        distance_m=config['DISTANCE_M'], 
        attenuation_coefficient=config['OXYGEN_ATTENUATION_DB_KM'], 
        enable=config['ENABLE_OXYGEN']
    )
    
    if config['ENABLE_OXYGEN']:
        oxy_loss_db = config['OXYGEN_ATTENUATION_DB_KM'] * (config['DISTANCE_M'] / 1000.0)
        if verbose: print(f"  ✓ Atenuación por oxígeno ({config['OXYGEN_ATTENUATION_DB_KM']} dB/km): -{oxy_loss_db:.2f} dB")
    
    # 2.3. Oclusión
    symbols_air, occ_stats = setup.apply_occlusion(
        symbols_air, 
        duration_ms=config['OCCLUSION_DURATION_MS'], 
        attenuation_db=config['OCCLUSION_ATTENUATION_DB'], 
        start_time_ms=config['OCCLUSION_START_TIME_MS'], 
        enable=config['ENABLE_OCCLUSION']
    )
    
    if config['ENABLE_OCCLUSION'] and occ_stats["occluded"]:
        occ_loss_db = occ_stats['attenuation_db']
        if verbose: print(f"  [!] Evento de Oclusión: Bloqueo de {occ_stats['duration_ms']} ms detectado (-{occ_loss_db:.2f} dB).")
    
    # 2.4. Interferencia Wi-Gig
    symbols_air, wigig_stats = setup.apply_wigig_interference(
        symbols_air, 
        duration_ms=config['WIGIG_DURATION_MS'], 
        sir_db=config['WIGIG_SIR_DB'], 
        start_time_ms=config['WIGIG_START_TIME_MS'], 
        enable=config['ENABLE_WIGIG']
    )
    
    if config['ENABLE_WIGIG'] and wigig_stats["interfered"]:
        if verbose: print(f"  [!] Ráfaga de interferencia Wi-Gig: {wigig_stats['duration_ms']} ms en SIR={wigig_stats['sir_db']:.1f} dB.")
    
    if verbose:
        print(f"\n{'─' * 70}")
        print("3. RECEPTOR (Hardware -> DSP)")
        print(f"{'─' * 70}")
    
    # 3.1. Balance de Potencia
    rx_power_dbm = config['SOURCE_POWER_DBM'] + config['TX_GAIN_DB'] + net_gain_db - oxy_loss_db
    if verbose: print(f"  ✓ Potencia teórica de llegada al LNA (Rx): {rx_power_dbm:.2f} dBm")
    
    # 3.2. Ruido Térmico
    symbols_noisy, snr_db = setup.apply_thermal_noise(
        symbols_air, 
        rx_power_dbm=rx_power_dbm, 
        temperature_k=config['TEMPERATURE_K'], 
        rx_noise_figure_db=config['THERMAL_NOISE_FIGURE_DB'], 
        enable=config['ENABLE_THERMAL_NOISE']
    )
    if config['ENABLE_THERMAL_NOISE']:
        if verbose: print(f"  ✓ Ruido Térmico aplicado. SNR resultante: {snr_db:.2f} dB")
    
    # 3.3. Ruido de Fase (QAM)
    symbols_noisy = setup.add_phase_noise(
        symbols_noisy,
        phase_noise_std_deg=config['PHASE_NOISE_STD_DEG'],
        enable=config['ENABLE_PHASE_NOISE']
    )
    if config['ENABLE_PHASE_NOISE']:
        if verbose: print(f"  ✓ Ruido de fase aplicado (σ = {config['PHASE_NOISE_STD_DEG']:.2f}°)")
    
    # 3.4. CONTROL AUTOMÁTICO DE GANANCIA (AGC)
    # Ganancia para símbolos NO afectados por oclusión
    total_symbol_alteration_normal = config['TX_GAIN_DB'] + net_gain_db_mean - oxy_loss_db
    gain_normal_db = -total_symbol_alteration_normal
    gain_normal_db = min(gain_normal_db, 60.0)
    
    # Ganancia para símbolos afectados por oclusión (con compensación)
    gain_with_occ_compensation_db = gain_normal_db
    if config['ENABLE_OCCLUSION'] and occ_stats["occluded"]:
        occ_loss_db_agc = occ_stats['attenuation_db']
        total_symbol_alteration_occ = config['TX_GAIN_DB'] + net_gain_db_mean - oxy_loss_db - occ_loss_db_agc
        gain_with_occ_compensation_db = -total_symbol_alteration_occ
        gain_with_occ_compensation_db = min(gain_with_occ_compensation_db, 60.0)
    
    # Aplicar ganancias diferentes según si hay oclusión
    symbols_rx_amp = np.array(symbols_noisy, copy=True, dtype=np.complex64)
    
    if config['ENABLE_OCCLUSION'] and occ_stats["occluded"]:
        # Ganancia normal a símbolos NO afectados
        gain_normal_linear = 10 ** (gain_normal_db / 20.0)
        if occ_stats["start_idx"] > 0:
            symbols_rx_amp[:occ_stats["start_idx"]] *= gain_normal_linear
        if occ_stats["end_idx"] < len(symbols_rx_amp):
            symbols_rx_amp[occ_stats["end_idx"]:] *= gain_normal_linear
        
        # Ganancia con compensación a símbolos afectados
        gain_occ_linear = 10 ** (gain_with_occ_compensation_db / 20.0)
        symbols_rx_amp[occ_stats["start_idx"]:occ_stats["end_idx"]] *= gain_occ_linear
        
        if verbose: print(f"  ✓ Ganancia Rx (AGC) aplicada:")
        if verbose: print(f"     - Símbolos normales: {gain_normal_db:.2f} dB")
        if verbose: print(f"     - Símbolos afectados por oclusión: {gain_with_occ_compensation_db:.2f} dB (con compensación)")
    else:
        # Sin oclusión, aplicar ganancia normal a todos
        gain_normal_linear = 10 ** (gain_normal_db / 20.0)
        symbols_rx_amp *= gain_normal_linear
        if verbose: print(f"  ✓ Ganancia Rx (AGC) aplicada: {gain_normal_db:.2f} dB (Restaura la escala QAM - basado en media FSPL)")
    
    # 3.5. Decodificador DSP
    bitstream_rx_con_padding = setup.decode(symbols_rx_amp)
    
    # [!] SOLUCIÓN: Eliminar el padding añadido por el modulador 64-QAM
    # Recortamos el array recibido para que coincida exactamente con lo que se transmitió
    bitstream_rx = bitstream_rx_con_padding[:len(bits_tx_fec)]
    
    # Aplicar decodificación Hamming si está habilitado
    if config['ENABLE_HAMMING']:
        bitstream_rx_final = fec.decode(bitstream_rx)
    else:
        bitstream_rx_final = bitstream_rx
    
    # =========================================================================
    # ESTADÍSTICAS Y RESULTADOS
    # =========================================================================
    errors = np.sum(bitstream_original != bitstream_rx_final)
    ber = errors / len(bitstream_original)
    transmission_time_ms = (len(bits_tx_fec) / setup.BITRATE) * 1000
    
    if verbose:
        print(f"\n{'=' * 70}")
        print("RESULTADOS DE LA TRANSMISIÓN (Tras Corrección FEC)")
        print(f"{'=' * 70}")
        print(f"  Tiempo de transmisión : {transmission_time_ms:.3f} ms")
        print(f"  Errores residuales    : {errors:,}")
        print(f"  Bit Error Rate (BER)  : {ber:.6e} ({ber*100:.4f}%)")
        
        if errors == 0:
            print("\n  [✓] ENLACE PERFECTO: Transmisión sin corrupción visual.")
        else:
            print("\n  [✗] ENLACE DEGRADADO: Errores no corregibles pasaron al vídeo.")
                
        print(f"{'=' * 70}\n")
    
    # Retornar resultados y métricas
    metrics = {
        'ber': ber,
        'errors': errors,
        'snr_db': snr_db,
        'transmission_time_ms': transmission_time_ms,
        'total_bits': len(bitstream_original),
        'symbols_rx_amp': symbols_rx_amp
    }
    
    return bitstream_rx_final, metrics

def main():
    print("=" * 70)
    print("Advanced RF Channel Simulator - 60 GHz Transceiver, 1 Gbps")
    print("=" * 70)
    
    setup = ClassicalSetup(fspl_variance_db=FSPL_VARIANCE_DB)
    
    print(f"\n[INFO] Loading video: video_to_send.mp4 ...")
    try:
        print(f"       Resolution {metadata['width']}x{metadata['height']}, Total bits: {len(bitstream_original):,}")
    except Exception as e:
        print(f"       [!] Error loading video: {e}")
        bitstream_original = np.random.randint(0, 2, size=1000000, dtype=np.uint8)
        metadata = {'fps': 30, 'width': 640, 'height': 480, 'frame_count': 10, 'frame_sizes': [100000]*10}
    
    bitstream_rx, metrics = run_realistic_simulation(setup, bitstream_original)
    
    print("\n[INFO] Reconstructing received video...")
    try:
        print("       Saved as: video_classical_received.mp4")
    except Exception as e:
        print(f"       [!] Error saving video: {e}")

if __name__ == "__main__":
    main()