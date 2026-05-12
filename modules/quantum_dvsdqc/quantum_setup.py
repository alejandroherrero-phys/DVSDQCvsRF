import numpy as np

class QuantumSetup:
    """Quantum state preparation and measurement (BB84 protocol with decoy states)."""
    def __init__(self, repetition_factor=15, mu_signal=0.8, mu_decoy=0.1, 
                 ratio_signal_pulses=0.8, detector_efficiency=0.4, dark_count_prob=1e-5, seed=42):
        self.repetition_factor = repetition_factor
        self.mu_signal = mu_signal
        self.mu_decoy = mu_decoy
        self.ratio_signal_pulses = ratio_signal_pulses # Renombrado para claridad
        
        self.detector_efficiency = detector_efficiency
        self.dark_count_prob = dark_count_prob
        self.rng = np.random.default_rng(seed)
        
        self.polarization_map = {
            (0, 0): 'H', (1, 0): 'V',
            (0, 1): 'D', (1, 1): 'A'
        }

    def quantum_transmitter(self, bitstream):
        """Alice: Prepare and emit quantum states."""
        redundant_bits = np.repeat(bitstream, self.repetition_factor)
        num_pulses = len(redundant_bits)
        
        alice_bases = self.rng.integers(0, 2, size=num_pulses)
        alice_states = np.array([self.polarization_map[(bit, base)] for bit, base in zip(redundant_bits, alice_bases)])
        
        # Uso de la nueva variable renombrada
        pulse_types_prob = [self.ratio_signal_pulses, (1 - self.ratio_signal_pulses)/2, (1 - self.ratio_signal_pulses)/2]
        pulse_types = self.rng.choice(['Signal', 'Decoy', 'Vacuum'], size=num_pulses, p=pulse_types_prob)
        
        mu_array = np.zeros(num_pulses)
        mu_array[pulse_types == 'Signal'] = self.mu_signal
        mu_array[pulse_types == 'Decoy'] = self.mu_decoy
        
        photon_counts = self.rng.poisson(lam=mu_array)
        
        return {
            'original_bits': bitstream,
            'redundant_bits': redundant_bits,
            'bases': alice_bases,
            'states': alice_states,
            'pulse_types': pulse_types,
            'photon_counts': photon_counts
        }

    def quantum_receiver(self, channel_photons, alice_data, channel_transmittance=1.0):
        """Bob: Receive, measure, and reconstruct quantum states."""
        num_pulses = len(channel_photons)
        
        # --- 1. CAPA FÍSICA ---
        surviving_photons = self.rng.binomial(channel_photons, self.detector_efficiency)
        true_clicks = surviving_photons > 0
        dark_clicks = self.rng.random(num_pulses) < self.dark_count_prob
        final_clicks = true_clicks | dark_clicks
        
        bob_bases = self.rng.integers(0, 2, size=num_pulses)
        match_bases = alice_data['bases'] == bob_bases
        
        random_bits = self.rng.integers(0, 2, size=num_pulses)
        physical_measurement = np.where(match_bases, alice_data['redundant_bits'], random_bits)
        measured_bits = np.where(true_clicks, physical_measurement, random_bits)
        
        # --- 2. CAPA LÓGICA DE RECONSTRUCCIÓN ---
        # 1. Filtramos Clicks: Para la reconstrucción, el fotón debe haber llegado (final_clicks),
        # debe ser un pulso de señal, Y MUY IMPORTANTE: Bob debe haber acertado la base (match_bases)
        valid_reconstruction_clicks = final_clicks & (alice_data['pulse_types'] == 'Signal') & match_bases
        
        # Para las estadísticas de Decoy (física pura), contamos los clicks sin importar la base
        signal_clicks = final_clicks & (alice_data['pulse_types'] == 'Signal')
        decoy_clicks = final_clicks & (alice_data['pulse_types'] == 'Decoy')
        
        num_original_bits = len(alice_data['original_bits'])
        
        # 2. Reconstruimos la matriz solo con los clicks donde las bases coinciden
        valid_matrix = valid_reconstruction_clicks.reshape((num_original_bits, self.repetition_factor))
        measured_matrix = measured_bits.reshape((num_original_bits, self.repetition_factor))
        
        reconstructed_bits = np.zeros(num_original_bits, dtype=int)
        
        # --- [NUEVO] Array para guardar el QBER de cada bloque ---
        block_qbers = np.zeros(num_original_bits, dtype=float)
        
        for i in range(num_original_bits):
            # Ahora valid_bits SOLO contiene los fotones seguros (bases conciliadas)
            valid_bits = measured_matrix[i][valid_matrix[i]]
            
            if len(valid_bits) > 0:
                counts = np.bincount(valid_bits)
                decided_bit = np.argmax(counts)
                reconstructed_bits[i] = decided_bit
                
                # --- [NUEVO] Cálculo del QBER Sifteado (Interno de Bob) ---
                total_sifted = len(valid_bits)
                majority_votes = np.max(counts) 
                errors = total_sifted - majority_votes
                block_qbers[i] = errors / total_sifted
                
            else:
                reconstructed_bits[i] = self.rng.integers(0, 2)
                # --- [NUEVO] Si no nos llegó ningún fotón útil, el error es del 50% ---
                block_qbers[i] = 0.5 
                
        # --- 3. ESTADÍSTICAS DE DECOY STATES Y TEORÍA ---
        num_signal_sent = np.sum(alice_data['pulse_types'] == 'Signal')
        num_decoy_sent = np.sum(alice_data['pulse_types'] == 'Decoy')
        
        num_signal_clicks = np.sum(signal_clicks)
        num_decoy_clicks = np.sum(decoy_clicks)
        
        # YIELD OBTENIDO
        actual_signal_yield = num_signal_clicks / num_signal_sent if num_signal_sent > 0 else 0
        actual_decoy_yield = num_decoy_clicks / num_decoy_sent if num_decoy_sent > 0 else 0
        actual_ratio = actual_signal_yield / actual_decoy_yield if actual_decoy_yield > 0 else 0
        
        # YIELD TEÓRICO
        eta_sys = self.detector_efficiency * channel_transmittance
        pd = self.dark_count_prob
        theo_signal_yield = 1 - (1 - pd) * np.exp(-eta_sys * self.mu_signal)
        theo_decoy_yield = 1 - (1 - pd) * np.exp(-eta_sys * self.mu_decoy)
        theo_ratio = theo_signal_yield / theo_decoy_yield if theo_decoy_yield > 0 else 0
        
        # --- [NUEVO] Promediamos el QBER de todos los bloques del vídeo ---
        average_sifted_qber = np.mean(block_qbers)
        
        stats = {
            # Valores Simulados
            'actual_signal_yield': actual_signal_yield,
            'actual_decoy_yield': actual_decoy_yield,
            'actual_ratio': actual_ratio,
            # Valores Teóricos
            'theo_signal_yield': theo_signal_yield,
            'theo_decoy_yield': theo_decoy_yield,
            'theo_ratio': theo_ratio,
            # --- [NUEVO] Añadimos la métrica de QBER al diccionario ---
            'average_sifted_qber': average_sifted_qber
        }
        return {
            'final_clicks': final_clicks,
            'measured_bits': measured_bits,
            'reconstructed_bits': reconstructed_bits,
            'stats': stats
        }
    

    def apply_channel_attenuation(self, channel_photons, distance=450.0,
                                  wavelength=850e-9, transmit_aperture=0.1,
                                  receiver_aperture=0.1, coupling_loss_db=3.0,
                                  alpha_att=1.5, sigma_i_2=0.1,
                                  toggle_geometric=True, toggle_atmospheric=True, toggle_scintillation=True):
        """Apply combined atmospheric attenuation with independent effect toggles."""
        num_pulses = len(channel_photons)
        
        # 0. Partimos de una probabilidad de supervivencia perfecta (100%)
        # Usamos np.ones para que sea un array compatible con el centelleo
        survival_prob = np.ones(num_pulses, dtype=np.float64)
        loss_stats = {}
        
        # 1. Pérdida Geométrica y de Acoplo
        if toggle_geometric:
            z_rayleigh = (np.pi * (transmit_aperture ** 2)) / wavelength
            beam_radius = transmit_aperture * np.sqrt(1 + (distance / z_rayleigh) ** 2)
            
            if beam_radius > receiver_aperture:
                t_geo = (receiver_aperture / beam_radius) ** 2 
            else:
                t_geo = 1.0
                
            t_coupling = 10 ** (-coupling_loss_db / 10.0)
            
            # Multiplicamos la atenuación a la probabilidad global
            survival_prob *= (t_geo * t_coupling)
            
            loss_stats['beam_radius_m'] = beam_radius
            loss_stats['t_geo_static'] = t_geo
            
        # 2. Pérdida Atmosférica (Smog)
        if toggle_atmospheric:
            distance_km = distance / 1000.0
            t_atm = np.exp(-alpha_att * distance_km)
            
            survival_prob *= t_atm
            loss_stats['t_atm_static'] = t_atm
            
        # 3. Centelleo Log-Normal (Turbulencia)
        if toggle_scintillation:
            mu_l = -sigma_i_2 / 2.0
            t_scintillation = self.rng.lognormal(mean=mu_l, sigma=np.sqrt(sigma_i_2), size=num_pulses)
            
            survival_prob *= t_scintillation
            loss_stats['scintillation_applied'] = True
            
        # 4. Clip de Seguridad
        # Vital si el centelleo está activo, ya que la turbulencia constructiva puede generar valores > 1.0
        survival_prob = np.clip(survival_prob, 0.0, 1.0)
        
        # 5. FILTRO BINOMIAL MAESTRO
        surviving_photons = self.rng.binomial(channel_photons, survival_prob)
        
        loss_stats['mean_survival_prob'] = np.mean(survival_prob)
        
        return surviving_photons, loss_stats
    
    def apply_channel_decoherence(self, channel_bits, flip_prob=0.02):
        """Apply quantum decoherence via stochastic bit-flip channel."""
        # 1. Generar máscara estocástica de flips
        # Evaluamos qué fotones sufren decoherencia en su polarización
        flips = self.rng.random(len(channel_bits)) < flip_prob
        
        # 2. Aplicar el Bit-Flip
        # Si flips es True, invertimos el bit (1 - bit). Si es False, lo dejamos igual.
        decohered_bits = np.where(flips, 1 - channel_bits, channel_bits)
        
        loss_stats = {
            'flip_probability': flip_prob,
            'total_flips': np.sum(flips),
            'flip_rate_actual': np.sum(flips) / len(channel_bits) if len(channel_bits) > 0 else 0
        }
        
        return decohered_bits, loss_stats


    def apply_occlusion(self, channel_photons, pulse_rate_hz=1e6, occlusion_duration_s=0.5, occlusions_per_second=0.05):
        """Simulate temporary beam blockage (line-of-sight interruption)."""
        num_pulses = len(channel_photons)
        total_time_s = num_pulses / pulse_rate_hz
        
        # 1. ¿Cuántos bloqueos ocurren en este tiempo total? (Estadística de Poisson)
        expected_occlusions = occlusions_per_second * total_time_s
        num_occlusions = self.rng.poisson(lam=expected_occlusions)
        
        # 2. ¿Cuántos pulsos abarca un solo bloqueo?
        pulses_per_occlusion = int(pulse_rate_hz * occlusion_duration_s)
        
        # 3. Crear máscara de bloqueo booleana
        is_blocked = np.zeros(num_pulses, dtype=bool)
        
        for _ in range(num_occlusions):
            # Elegir un punto de inicio aleatorio para la oclusión
            start_idx = self.rng.integers(0, num_pulses)
            end_idx = min(start_idx + pulses_per_occlusion, num_pulses)
            is_blocked[start_idx:end_idx] = True
            
        # 4. Aplicar el bloqueo: los fotones en los índices bloqueados se vuelven 0
        surviving_photons = np.where(is_blocked, 0, channel_photons)
        
        loss_stats = {
            'total_time_simulated_s': total_time_s,
            'num_occlusion_events': num_occlusions,
            'pulses_blocked': np.sum(is_blocked),
            'blockage_ratio': np.sum(is_blocked) / num_pulses if num_pulses > 0 else 0
        }
        
        return surviving_photons, loss_stats
    

    def apply_eve_interception(self, channel_photons, alice_bits, interception_fraction=0.5):
        """Simulate intercept-resend (active) eavesdropping attack by Eve."""
        num_pulses = len(channel_photons)
        
        # 1. Determinar qué pulsos intercepta Eve
        intercepted_mask = self.rng.random(num_pulses) < interception_fraction
        
        # 2. Eve mide los fotones interceptados (adivinando la base)
        eve_bases = self.rng.integers(0, 2, size=num_pulses)
        
        # Asumimos que Eve tiene detectores perfectos para simplificar su modelo,
        # pero como no sabe la base de Alice, el 50% de las veces fuerza un colapso aleatorio.
        random_bits = self.rng.integers(0, 2, size=num_pulses)
        
        # Para saber si Eve adivinó la base, tendríamos que pasar alice_bases, 
        # pero es más limpio simular el colapso directamente con un 25% de error inyectado.
        # Físicamente: Si Eve mide en base equivocada (50%), colapsa 50/50. 
        # O sea, 25% de las veces Eve lee (y reenvía) el bit al revés.
        eve_errors = self.rng.random(num_pulses) < 0.25
        
        # Bits que Eve decide reenviar a Bob
        eve_measured_bits = np.where(eve_errors, 1 - alice_bits, alice_bits)
        
        # 3. Eve inyecta sus bits de vuelta al canal
        # Los fotones que Eve no interceptó siguen teniendo el bit original de Alice.
        channel_bits_after_eve = np.where(intercepted_mask, eve_measured_bits, alice_bits)
        
        # 4. Eve altera la estadística de fotones (El ataque a los Decoy States)
        # Eve usa su propio láser para reenviar. Supongamos que reenvía con mu = 0.5 siempre,
        # porque no sabe distinguir un pulso Signal de un Decoy.
        eve_mu = 0.5
        eve_photons = self.rng.poisson(lam=eve_mu, size=num_pulses)
        
        # El canal ahora tiene una mezcla de los fotones originales y los de Eve
        channel_photons_after_eve = np.where(intercepted_mask, eve_photons, channel_photons)
        
        loss_stats = {
            'interception_fraction': interception_fraction,
            'pulses_intercepted': np.sum(intercepted_mask)
        }
        
        return channel_photons_after_eve, channel_bits_after_eve, loss_stats

    def apply_eve_beam_splitting(self, channel_photons, alice_data, interception_fraction=0.5, eve_detector_efficiency=1.0):
        """Simulate passive beam-splitting (eavesdropping) attack by Eve."""
        """
        Simula un ataque de Beam Splitting adaptado a QSPD (Transmisión Directa con Redundancia).
        Eve usa un divisor de haz para robar fotones, los mide a ciegas con su propio hardware
        (sin dark counts) y reconstruye el vídeo usando voto mayoritario sobre todos sus clicks.
        
        :param channel_photons: Fotones presentes en el canal antes del ataque.
        :param alice_data: Diccionario con los datos originales emitidos por Alice.
        :param interception_fraction: Fracción del haz que Eve desvía hacia su equipo.
        :param eve_detector_efficiency: Eficiencia del hardware de Eve (por defecto 1.0, equipo perfecto).
        :return: Bits de vídeo reconstruidos por Eve, fotones que sobreviven hacia Bob, y estadísticas.
        """
        num_pulses = len(channel_photons)
        
        # --- 1. CAPA FÍSICA: DIVISIÓN DEL HAZ ---
        # Filtro binomial: divide los fotones entre Eve y Bob según la fracción de intercepción
        eve_photons = self.rng.binomial(channel_photons, interception_fraction)
        bob_photons = channel_photons - eve_photons
        
        # --- 2. CAPA FÍSICA: DETECCIÓN DE EVE ---
        # Eve tiene su propia eficiencia y asumimos que tiene detectores enfriados a 0K (0 dark counts)
        surviving_eve = self.rng.binomial(eve_photons, eve_detector_efficiency)
        eve_clicks = surviving_eve > 0
        
        # --- 3. CAPA CUÁNTICA: MEDICIÓN DE EVE A CIEGAS ---
        # Eve elige bases al azar porque no tiene forma de saber las de Alice
        eve_bases = self.rng.integers(0, 2, size=num_pulses)
        match_bases_eve = alice_data['bases'] == eve_bases
        
        # Si Eve acierta la base, lee el bit real. Si falla, el estado colapsa (ruido aleatorio 50/50).
        random_bits_eve = self.rng.integers(0, 2, size=num_pulses)
        physical_measurement_eve = np.where(match_bases_eve, alice_data['redundant_bits'], random_bits_eve)
        
        # Solo importan los bits donde el detector de Eve realmente hizo "click"
        measured_bits_eve = np.where(eve_clicks, physical_measurement_eve, random_bits_eve)
        
        # --- 4. CAPA LÓGICA: RECONSTRUCCIÓN QSPD DE EVE ---
        num_original_bits = len(alice_data['original_bits'])
        
        clicks_matrix_eve = eve_clicks.reshape((num_original_bits, self.repetition_factor))
        measured_matrix_eve = measured_bits_eve.reshape((num_original_bits, self.repetition_factor))
        
        eve_reconstructed_bits = np.zeros(num_original_bits, dtype=int)
        
        for i in range(num_original_bits):
            # VOTO MAYORITARIO BRUTO: Eve usa TODOS los fotones que ha cazado en el bloque 'i',
            # sin importarle si la base era correcta o no, apoyándose en la estadística (75% de acierto).
            block_clicks = measured_matrix_eve[i][clicks_matrix_eve[i]]
            
            if len(block_clicks) > 0:
                counts = np.bincount(block_clicks)
                eve_reconstructed_bits[i] = np.argmax(counts) 
            else:
                # Si a Eve no le llegó ni un solo fotón en este bloque, tiene que adivinar (50% error)
                eve_reconstructed_bits[i] = self.rng.integers(0, 2)
                
        loss_stats = {
            'interception_fraction': interception_fraction,
            'eve_detector_efficiency': eve_detector_efficiency,
            'photons_stolen': np.sum(eve_photons),
            'eve_total_clicks': np.sum(eve_clicks)
        }
        
        return eve_reconstructed_bits, bob_photons, loss_stats

# === PRUEBA DE TEORÍA VS SIMULACIÓN ===
if __name__ == "__main__":
    test_bitstream = np.random.randint(0, 2, size=1000000)
    setup = QuantumSetup(repetition_factor=15, mu_signal=0.8, mu_decoy=0.1, ratio_signal_pulses=0.8)
    
    alice_data = setup.quantum_transmitter(test_bitstream)
    bob_data = setup.quantum_receiver(alice_data['photon_counts'], alice_data)
    
    s = bob_data['stats']
    
    print("=" * 52)
    print("YIELD PERFORMANCE COMPARISON (Theory vs Simulation)")
    print("=" * 52)
    print(f"{'Metric':<20} | {'Simulated':<12} | {'Theoretical':<15}")
    print("-" * 52)
    print(f"{'Signal Yield':<20} | {s['actual_signal_yield']:.6f}     | {s['theo_signal_yield']:.6f}")
    print(f"{'Decoy Yield':<20} | {s['actual_decoy_yield']:.6f}     | {s['theo_decoy_yield']:.6f}")
    print("-" * 52)
    print(f"{'Ratio (Rel.)':<20} | {s['actual_ratio']:.4f}x      | {s['theo_ratio']:.4f}x")
    print("\n[Note]: When channel attenuation and Eve attacks are included,")
    print("this theoretical ratio serves as baseline for anomaly detection.")