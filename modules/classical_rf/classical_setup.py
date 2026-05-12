"""
Classical RF Communication Module

64-QAM Transceiver at 60 GHz with 1 Gbps bitrate.
Implements realistic channel effects including FSPL, oxygen absorption,
occlusion, thermal noise, phase noise, and Wi-Gig interference.
"""
import numpy as np


class ClassicalSetup:
    """64-QAM RF channel simulator at 60 GHz, 1 Gbps."""
    
    CARRIER_FREQ = 60e9
    BITRATE = 1e9
    BITS_PER_SYMBOL = 6
    CONSTELLATION_SIZE = 2 ** BITS_PER_SYMBOL
    SYMBOL_RATE = BITRATE / BITS_PER_SYMBOL
    
    def __init__(self, fspl_variance_db=2.0):
        """Initialize 64-QAM simulator with FSPL log-normal variance."""
        self.constellation = self._create_64qam_constellation()
        self.FSPL_VARIANCE_DB = fspl_variance_db
    
    def _create_64qam_constellation(self):
        """Create 64-QAM constellation (64 complex symbols)."""
        amplitudes = np.array([-7, -5, -3, -1, 1, 3, 5, 7], dtype=np.float32)
        normalization = np.sqrt(42)  
        amplitudes = amplitudes / normalization
        
        constellation = np.zeros(64, dtype=np.complex64)
        idx = 0
        for i_val in amplitudes:
            for q_val in amplitudes:
                constellation[idx] = i_val + 1j * q_val
                idx += 1
        
        return constellation
    
    def get_constellation(self):
        """Return 64-QAM constellation table."""
        return self.constellation.copy()
    
    def get_system_parameters(self):
        """Return system parameters dictionary."""
        return {
            'carrier_frequency_hz': self.CARRIER_FREQ,
            'bitrate_bps': self.BITRATE,
            'bits_per_symbol': self.BITS_PER_SYMBOL,
            'constellation_size': self.CONSTELLATION_SIZE,
            'symbol_rate_sps': self.SYMBOL_RATE,
        }

    def encode(self, bitstream):
        """Encode bitstream to 64-QAM symbols."""
        bitstream = np.asarray(bitstream, dtype=np.uint8)
        
        remainder = len(bitstream) % self.BITS_PER_SYMBOL
        if remainder != 0:
            padding_needed = self.BITS_PER_SYMBOL - remainder
            bitstream = np.pad(bitstream, (0, padding_needed), mode='constant', constant_values=0)
        
        num_symbols = len(bitstream) // self.BITS_PER_SYMBOL
        bit_blocks = bitstream.reshape(num_symbols, self.BITS_PER_SYMBOL)
        
        weights = (2 ** (self.BITS_PER_SYMBOL - 1 - np.arange(self.BITS_PER_SYMBOL))).astype(np.uint8)
        indices = (bit_blocks * weights).sum(axis=1).astype(np.uint8)
        
        symbols = self.constellation[indices]
        return symbols.astype(np.complex64)
    
    def apply_tx_amplifier(self, symbols, gain_db=0.0):
        """Apply transmitter amplification gain to symbols."""
        gain_linear = 10 ** (gain_db / 20.0)
        return (symbols * gain_linear).astype(np.complex64)

    def apply_fspl(self, symbols, distance_m=450, tx_antenna_dbi=38.0, rx_antenna_dbi=38.0, enable=True):
        """Apply free-space path loss (FSPL) and antenna gains per Friis equation."""
        symbols = np.asarray(symbols, dtype=np.complex64)
        
        # Diccionario para devolver información de pérdidas al main()
        loss_info = {
            "fspl_puro_db": 0.0,
            "fspl_puro_db_mean": 0.0,
            "net_gain_db": 0.0,
            "tx_antenna_dbi": tx_antenna_dbi,
            "rx_antenna_dbi": rx_antenna_dbi
        }
        
        if not enable:
            return symbols, loss_info
            
        distance_m = max(distance_m, 1e-9)
        
        # 1. Calculamos la pérdida matemática pura media (ej: 121.07 dB)
        fspl_puro_db_mean = 20 * np.log10(distance_m) + 20 * np.log10(self.CARRIER_FREQ) - 147.55
        
        # 2. Generar valores Log-Normal de FSPL cada 1,000,000 bits (bloques de ~166,667 símbolos)
        bits_per_block = 50000  # Bloque de 1 millón de bits
        symbols_per_block = bits_per_block // self.BITS_PER_SYMBOL  # ~166,667 símbolos
        
        num_symbols = len(symbols)
        num_blocks = (num_symbols + symbols_per_block - 1) // symbols_per_block  # Redondear hacia arriba
        
        sigma = self.FSPL_VARIANCE_DB / 10.0  # Convertir dB -> escala de potencia
        mu = np.log(10 ** (fspl_puro_db_mean / 10.0)) - sigma ** 2 / 2.0
        
        # Generar un valor FSPL por bloque
        fspl_linear_blocks = np.random.lognormal(mu, sigma, size=num_blocks)
        fspl_values_db_blocks = 10 * np.log10(fspl_linear_blocks)
        
        # Expandir los valores de bloque a todos los símbolos
        fspl_values_db = np.repeat(fspl_values_db_blocks, symbols_per_block)[:num_symbols]
        
        # La convertimos en atenuación (negativa) para que la suma sea intuitiva (ej: -121.07 dB)
        atenuacion_espacio_db = -fspl_values_db
        
        # 3. Le SUMAMOS literalmente la ganancia de ambas antenas (igual para todos los símbolos)
        # Ej: -121.07 dB + 38.0 dBi + 38.0 dBi = -45.07 dB (Esta es la ganancia neta del canal)
        net_channel_gain_db = atenuacion_espacio_db + tx_antenna_dbi + rx_antenna_dbi
        
        # Guardar información en el diccionario para tus estadísticas
        loss_info["fspl_puro_db"] = fspl_values_db.mean()  # Valor medio realizado
        loss_info["fspl_puro_db_mean"] = fspl_puro_db_mean  # Valor teórico medio
        loss_info["net_gain_db"] = net_channel_gain_db.mean()  # Valor medio de ganancia neta
        
        # Calcular la ganancia neta media teórica para el AGC (basada en fspl_puro_db_mean)
        atenuacion_espacio_media_db = -fspl_puro_db_mean
        net_channel_gain_db_mean = atenuacion_espacio_media_db + tx_antenna_dbi + rx_antenna_dbi
        loss_info["net_gain_db_mean"] = net_channel_gain_db_mean  # Para cálculo AGC

        
        # 4. Conversión a lineal para afectar la amplitud (voltaje) de los símbolos I/Q
        channel_linear = 10 ** (net_channel_gain_db / 20.0)
        
        # 5. Multiplicamos los símbolos por el multiplicador lineal del canal (mismo valor por bloque)
        symbols_attenuated = symbols * channel_linear
        
        return symbols_attenuated.astype(np.complex64), loss_info
        
    def apply_oxygen_attenuation(self, symbols, distance_m=450, attenuation_coefficient=14.0, enable=True):
        """Apply atmospheric oxygen absorption attenuation."""
        symbols = np.asarray(symbols, dtype=np.complex64)
        if not enable:
            return symbols
            
        distance_km = distance_m / 1000.0
        attenuation_db = attenuation_coefficient * distance_km
        attenuation_linear = 10 ** (-attenuation_db / 20.0)
        
        symbols_attenuated = symbols * attenuation_linear
        return symbols_attenuated.astype(np.complex64)
    
    def apply_wigig_interference(self, symbols, duration_ms=15.0, sir_db=-5.0, start_time_ms=None, enable=True):
        """Simulate Wi-Gig (802.11ad/ay) interference burst with given SIR."""
        symbols_interfered = np.array(symbols, copy=True, dtype=np.complex64)
        
        if not enable:
            return symbols_interfered, {"interfered": False, "duration_ms": 0.0, "sir_db": 0.0}
            
        num_symbols = len(symbols_interfered)
        duration_s = duration_ms / 1000.0
        symbols_affected = int(duration_s * self.SYMBOL_RATE)
        symbols_affected = min(symbols_affected, num_symbols)
        
        if symbols_affected == 0:
            return symbols_interfered, {"interfered": False}
            
        # Determinar el inicio de la ráfaga (aleatorio si no se especifica)
        if start_time_ms is None:
            max_start_idx = max(0, num_symbols - symbols_affected)
            start_idx = np.random.randint(0, max_start_idx + 1) if max_start_idx > 0 else 0
        else:
            start_s = start_time_ms / 1000.0
            start_idx = int(start_s * self.SYMBOL_RATE)
            start_idx = min(max(start_idx, 0), num_symbols - 1)
            
        end_idx = min(start_idx + symbols_affected, num_symbols)
        
        # Calcular la potencia de la señal en ese segmento exacto
        signal_simulated_power = np.mean(np.abs(symbols_interfered[start_idx:end_idx])**2)
        
        # Calcular la varianza del "ruido de interferencia" basándose en el SIR
        sir_linear = 10 ** (sir_db / 10.0)
        interference_variance = signal_simulated_power / sir_linear
        std_dev = np.sqrt(interference_variance / 2.0)
        
        # Generar la señal interferente (ruido complejo)
        interf_i = np.random.normal(0, std_dev, end_idx - start_idx)
        interf_q = np.random.normal(0, std_dev, end_idx - start_idx)
        complex_interference = (interf_i + 1j * interf_q).astype(np.complex64)
        
        # SUMAR la interferencia a la señal original (colisión en el aire)
        symbols_interfered[start_idx:end_idx] += complex_interference
        
        stats = {
            "interfered": True,
            "duration_ms": float(duration_ms),
            "sir_db": float(sir_db),
            "start_idx": start_idx,
            "end_idx": end_idx,
            "symbols_affected": end_idx - start_idx
        }
        return symbols_interfered, stats
    

    def apply_occlusion(self, symbols, duration_ms=500.0, attenuation_db=20.0, start_time_ms=None, enable=True):
        """Apply temporary signal blockage (occlusion/shadowing) typical at 60 GHz."""
        symbols_occluded = np.array(symbols, copy=True, dtype=np.complex64)
        
        # Si está desactivado, devolvemos los símbolos intactos y estadísticas nulas
        if not enable:
            return symbols_occluded, {"occluded": False, "duration_ms": 0.0, "attenuation_db": 0.0, "start_idx": 0, "end_idx": 0, "symbols_affected": 0}
            
        num_symbols = len(symbols_occluded)
        duration_s = duration_ms / 1000.0
        symbols_affected = int(duration_s * self.SYMBOL_RATE)
        symbols_affected = min(symbols_affected, num_symbols)
        
        if symbols_affected == 0:
            return symbols_occluded, {"occluded": False}
            
        if start_time_ms is None:
            max_start_idx = max(0, num_symbols - symbols_affected)
            start_idx = np.random.randint(0, max_start_idx + 1) if max_start_idx > 0 else 0
        else:
            start_s = start_time_ms / 1000.0
            start_idx = int(start_s * self.SYMBOL_RATE)
            start_idx = min(max(start_idx, 0), num_symbols - 1)
            
        end_idx = min(start_idx + symbols_affected, num_symbols)
        occlusion_linear = 10 ** (-attenuation_db / 20.0)
        
        symbols_occluded[start_idx:end_idx] *= occlusion_linear
        
        stats = {
            "occluded": True,
            "duration_ms": float(duration_ms),
            "attenuation_db": float(attenuation_db),
            "start_idx": start_idx,
            "end_idx": end_idx,
            "symbols_affected": end_idx - start_idx
        }
        return symbols_occluded.astype(np.complex64), stats

    def apply_thermal_noise(self, symbols, rx_power_dbm, temperature_k=300.0, rx_noise_figure_db=5.0, enable=True):
        """Apply thermal noise (AWGN) to symbols."""
        K_B = 1.380649e-23
        bandwidth_hz = self.SYMBOL_RATE
        noise_figure_linear = 10 ** (rx_noise_figure_db / 10.0)
        
        noise_power_w = K_B * temperature_k * bandwidth_hz * noise_figure_linear
        rx_power_w = 10 ** ((rx_power_dbm - 30.0) / 10.0)
        
        snr_linear = rx_power_w / noise_power_w
        snr_db = 10 * np.log10(snr_linear)
        
        # Si el ruido está desactivado, devolvemos la señal limpia pero informamos del SNR teórico
        if not enable:
            return symbols.astype(np.complex64), float(snr_db)
            
        signal_simulated_power = np.mean(np.abs(symbols)**2)
        noise_variance = signal_simulated_power / snr_linear
        std_dev = np.sqrt(noise_variance / 2.0)
        
        noise_i = np.random.normal(0, std_dev, len(symbols))
        noise_q = np.random.normal(0, std_dev, len(symbols))
        complex_noise = (noise_i + 1j * noise_q).astype(np.complex64)
        
        symbols_rx = symbols + complex_noise
        return symbols_rx.astype(np.complex64), float(snr_db)
    
    def add_phase_noise(self, symbols, phase_noise_std_deg=5.0, enable=True):
        """Apply phase noise to symbols."""
        """
        Añade ruido de fase a los símbolos QAM.
        El ruido de fase es típico de osciladores reales y degrada la modulación.
        
        :param symbols: Símbolos complejos a los que añadir ruido de fase
        :param phase_noise_std_deg: Desviación estándar del ruido de fase en grados
        :param enable: Si False, devuelve los símbolos sin cambios
        :return: Símbolos con ruido de fase añadido
        """
        symbols = np.asarray(symbols, dtype=np.complex64)
        
        if not enable or phase_noise_std_deg <= 0:
            return symbols
        
        # Convertir desviación estándar de grados a radianes
        phase_noise_std_rad = np.deg2rad(phase_noise_std_deg)
        
        # Generar ruido de fase para cada símbolo (gaussiano)
        phase_noise = np.random.normal(0, phase_noise_std_rad, len(symbols))
        
        # Aplicar rotación de fase a cada símbolo
        rotation = np.exp(1j * phase_noise).astype(np.complex64)
        symbols_with_phase_noise = symbols * rotation
        
        return symbols_with_phase_noise.astype(np.complex64)

    def apply_rx_amplifier(self, symbols, gain_db=0.0):
        """Apply receiver amplification gain to symbols."""
        """Aplica una ganancia fija en dB a los símbolos recibidos antes de decodificar."""
        gain_linear = 10 ** (gain_db / 20.0)
        return (symbols * gain_linear).astype(np.complex64)
    
    def decode(self, symbols):
        """Decode 64-QAM symbols to bitstream."""
        """Decodifica símbolos 64-QAM en bitstream (Lógica DSP pura)."""
        symbols = np.asarray(symbols, dtype=np.complex64)
        
        chunk_size = 100000
        num_symbols = len(symbols)
        indices_list = []
        
        for start_idx in range(0, num_symbols, chunk_size):
            end_idx = min(start_idx + chunk_size, num_symbols)
            chunk = symbols[start_idx:end_idx]
            
            distances = np.abs(chunk[:, None] - self.constellation[None, :])
            indices_chunk = np.argmin(distances, axis=1).astype(np.uint8)
            indices_list.append(indices_chunk)
        
        indices = np.concatenate(indices_list)
        
        bit_positions = self.BITS_PER_SYMBOL - 1 - np.arange(self.BITS_PER_SYMBOL)
        bit_mask = (2 ** bit_positions).astype(np.uint8)
        
        bitstream = ((indices[:, None] & bit_mask) >> bit_positions).astype(np.uint8).flatten()
        return bitstream