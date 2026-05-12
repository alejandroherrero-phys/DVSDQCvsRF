import numpy as np
from modules.quantum_dvsdqc.quantum_setup import QuantumSetup
from modules.utils.fec_hamming import Hamming74

class QuantumSimulator:
    """Quantum U-FSO channel simulator with BB84 + decoy states protocol."""
    def __init__(self, setup_params=None, channel_params=None, toggles=None):
        # 1. Parámetros de Alice y Bob
        default_setup = {
            'repetition_factor': 50,
            'mu_signal': 0.5, 'mu_decoy': 0.1,
            'ratio_signal_pulses': 0.8, 'detector_efficiency': 0.4, 
            'dark_count_prob': 1e-5, 'seed': 12
        }
        self.setup_params = default_setup if setup_params is None else {**default_setup, **setup_params}
        self.q_setup = QuantumSetup(**self.setup_params)
        
        # 2. Parámetros del Canal
        default_channel = {
            'distance': 450.0, 'wavelength': 850e-9, 
            'transmit_aperture': 0.1, 'receiver_aperture': 0.1,      
            'coupling_loss_db': 3.0, 'alpha_att': 1.5,              
            'sigma_i_2': 0.1, 'pulse_rate_hz': 1e8,          
            'flip_prob': 0.02, 'occlusion_duration_s': 0.5,   
            'occlusions_per_second': 0.05, 'eve_interception_fraction': 0.5
        }
        self.channel_params = default_channel if channel_params is None else {**default_channel, **channel_params}
        
        # 3. Interruptores
        default_toggles = {
            'geometric_loss': True, 'atmospheric_loss': True, 'scintillation': True,
            'decoherence': True, 'occlusion': False, 'eve_attack': False,
            'use_fec': True , 'eve_beam_split':False
        }
        self.toggles = default_toggles if toggles is None else {**default_toggles, **toggles}
        
        if self.toggles['use_fec']:
            self.codec = Hamming74()

    def _calculate_optimal_chunk_size(self, num_bits):
        """Dynamically calculate chunk size based on available memory."""
        # Limit: ~500MB per chunk in memory
        MAX_CHUNK_MEMORY_MB = 500
        MAX_CHUNK_MEMORY_BYTES = MAX_CHUNK_MEMORY_MB * 1024 * 1024
        
        # Rough estimate: num_bits * repetition_factor * 8 bytes (multiple arrays)
        bytes_per_logical_bit = self.setup_params['repetition_factor'] * 20
        optimal_chunk = int(MAX_CHUNK_MEMORY_BYTES / bytes_per_logical_bit)
        
        # Min 1000 bits, max 100k bits
        return max(1000, min(100000, optimal_chunk))

    def run_simulation(self, num_bits=None, video_bitstream=None):
        """Execute quantum channel simulation."""
        # --- PASO 0: VALIDACIÓN Y GENERACIÓN DE BITSTREAM DE ENTRADA ---
        if video_bitstream is not None:
            video_bitstream = np.asarray(video_bitstream, dtype=int)
            if video_bitstream.ndim != 1:
                raise ValueError("video_bitstream debe ser un array 1D")
            if not np.all((video_bitstream == 0) | (video_bitstream == 1)):
                raise ValueError("video_bitstream debe contener solo 0s y 1s")
            num_bits = len(video_bitstream)
        else:
            if num_bits is None:
                num_bits = 10000
            video_bitstream = self.q_setup.rng.integers(0, 2, size=num_bits)
        
        # Calcular chunk size automáticamente
        chunk_size = self._calculate_optimal_chunk_size(num_bits)
        
        if num_bits <= chunk_size:
            print(f"[SIMULACIÓN] Procesando {num_bits:,} bits directamente")
            return self._process_chunk(video_bitstream)
        
        # Procesamiento por chunks
        print(f"[SIMULACIÓN] {num_bits:,} bits detectados")
        print(f"[CHUNKS] Tamaño óptimo: {chunk_size:,} bits/chunk (repetition_factor={self.setup_params['repetition_factor']})")
        
        chunks = np.array_split(video_bitstream, np.ceil(num_bits / chunk_size).astype(int))
        
        # Acumuladores
        output_bitstream = np.array([], dtype=int)
        total_qber = []
        total_ber = []
        chunk_count = len(chunks)
        
        print(f"[INICIO] {chunk_count} chunks a procesar\n")
        
        for i, chunk in enumerate(chunks):
            chunk_bits = len(chunk)
            print(f"  [{i+1}/{chunk_count}] Chunk: {chunk_bits:,} bits...", end=" ", flush=True)
            
            chunk_results = self._process_chunk(chunk)
            
            output_bitstream = np.concatenate([output_bitstream, chunk_results['output_bitstream']])
            total_qber.append(chunk_results['QBER_bruto'])
            total_ber.append(chunk_results['BER_final'])
            
            print(f"✓ (QBER={chunk_results['QBER_bruto']*100:.2f}%)")
        
        # Resultados finales
        final_results = {
            'QBER_bruto': np.mean(total_qber),
            'BER_final': np.mean(total_ber),
            'Bitrate_kbps': 0,
            'output_bitstream': output_bitstream,
            'input_bitstream': video_bitstream,
            'eve_ber': 0.5,
            'channel_stats': {},
            'decoy_stats': {'actual_ratio': 0, 'theo_ratio': 0}
        }
        
        print(f"\n[✓ FINALIZADO] QBER Promedio: {final_results['QBER_bruto']*100:.2f}%, BER: {final_results['BER_final']*100:.4f}%")
        
        return final_results

    def _process_chunk(self, video_bitstream):
        """Process single chunk: Alice → Channel → Bob."""
        num_bits = len(video_bitstream)
        
        num_bits = len(video_bitstream)
        
        # STEP 1: ALICE
        if self.toggles['use_fec']:
            logical_bitstream, pad = self.codec.encode(video_bitstream)
        else:
            logical_bitstream = video_bitstream
            pad = 0

        alice_data = self.q_setup.quantum_transmitter(logical_bitstream)
        channel_photons = alice_data['photon_counts']
        channel_bits = alice_data['redundant_bits']
        
        # STEP 1.5: EVE BEAM-SPLITTING ATTACK
        eve_ber = 0.5
        if self.toggles["eve_beam_split"]:
            eve_measured_bits, channel_photons, _ = self.q_setup.apply_eve_beam_splitting(
                channel_photons=channel_photons,
                alice_data=alice_data,
                interception_fraction=self.channel_params['eve_interception_fraction'],
                eve_detector_efficiency=1.0
            )
            
            if self.toggles['use_fec']:
                eve_final_bits = self.codec.decode(eve_measured_bits, pad)
            else:
                eve_final_bits = eve_measured_bits
                
            eve_errors = np.sum(video_bitstream != eve_final_bits)
            eve_ber = eve_errors / num_bits
            
        # STEP 2: CHANNEL (Attenuation)
        channel_photons, atten_stats = self.q_setup.apply_channel_attenuation(
            channel_photons=channel_photons, distance=self.channel_params['distance'],
            wavelength=self.channel_params['wavelength'],
            transmit_aperture=self.channel_params['transmit_aperture'],
            receiver_aperture=self.channel_params['receiver_aperture'],
            coupling_loss_db=self.channel_params['coupling_loss_db'],
            alpha_att=self.channel_params['alpha_att'],
            sigma_i_2=self.channel_params['sigma_i_2'],
            toggle_geometric=self.toggles['geometric_loss'],
            toggle_atmospheric=self.toggles['atmospheric_loss'],
            toggle_scintillation=self.toggles['scintillation']
        )
        
        # STEP 3: NOISE AND EVE
        if self.toggles['decoherence']:
            channel_bits, _ = self.q_setup.apply_channel_decoherence(channel_bits, self.channel_params['flip_prob'])
        if self.toggles['eve_attack']:
            channel_photons, channel_bits, _ = self.q_setup.apply_eve_interception(
                channel_photons, channel_bits, self.channel_params['eve_interception_fraction']
            )
            
        
        # STEP 4: BOB
        modified_alice_data = alice_data.copy()
        modified_alice_data['redundant_bits'] = channel_bits
        
        # Extract average channel transmittance
        t_canal = atten_stats.get('mean_survival_prob', 1.0)
        
        # Pass transmittance to Bob for theory adjustment
        bob_data = self.q_setup.quantum_receiver(
            channel_photons,
            modified_alice_data,
            channel_transmittance=t_canal
        )

        measured_logical_bits = bob_data['reconstructed_bits']
        if self.toggles['use_fec']:
            final_video_bits = self.codec.decode(measured_logical_bits, pad)
        else:
            final_video_bits = measured_logical_bits

        # STEP 5: METRICS
        results = self._calculate_metrics(alice_data, bob_data, num_bits, video_bitstream, final_video_bits)
        results['channel_stats'] = atten_stats
        results['eve_ber'] = eve_ber
        results['input_bitstream'] = video_bitstream
        results['output_bitstream'] = final_video_bits
        return results

    def _calculate_metrics(self, alice_data, bob_data, num_bits, original_video, final_video):
        """Calculate QBER and final BER metrics."""
        # Raw QBER
        signal_mask = (alice_data['pulse_types'] == 'Signal')
        signal_clicks = bob_data['final_clicks'] & signal_mask
        raw_errors = np.sum(alice_data['redundant_bits'][signal_clicks] != bob_data['measured_bits'][signal_clicks])
        raw_qber = raw_errors / np.sum(signal_clicks) if np.sum(signal_clicks) > 0 else 0.5
        
        # Final BER
        reconstruction_errors = np.sum(original_video != final_video)
        final_error_rate = reconstruction_errors / num_bits
        
        # Bitrate
        coding_rate = 4.0 / 7.0 if self.toggles['use_fec'] else 1.0
        base_bitrate = (self.channel_params['pulse_rate_hz'] / self.setup_params['repetition_factor']) * coding_rate
        
        return {
            'QBER_bruto': raw_qber,
            'BER_final': final_error_rate,
            'Bitrate_kbps': base_bitrate / 1000,
            'decoy_stats': bob_data['stats']
        }

if __name__ == "__main__":
    canal_params = {'alpha_att': 1.2, 'eve_interception_fraction': 0.3}
    toggles = {'use_fec': True, 'eve_attack': False, 'atmospheric_loss': True,'eve_beam_split':False}
    
    sim = QuantumSimulator(toggles=toggles, channel_params=canal_params)
    results = sim.run_simulation(num_bits=10000)
    
    print("\n" + "="*60)
    print(" 📊 RESULTADOS DE MONITORIZACIÓN DEL ENLACE CUÁNTICO")
    print("="*60)
    print(f"🔹 QBER Bruto (Capa Física)    : {results['QBER_bruto']*100:.2f}%")
    print(f"🔹 BER Final (Capa Vídeo)     : {results['BER_final']*100:.4f}%")
    print(f"🔹 Bitrate Útil               : {results['Bitrate_kbps']:.2f} kbps")
    print("-" * 60)
    
    actual = results['decoy_stats'].get('actual_ratio', 0)
    theo = results['decoy_stats'].get('theo_ratio', 0)
    if theo > 0:
        desviacion = abs(actual - theo) / theo * 100
        print(f"📈 Ratio Signal/Decoy Teórico : {theo:.4f}")
        print(f"📈 Ratio Signal/Decoy Medido  : {actual:.4f}")
        print(f"⚠️  Desviación de Intensidad   : {desviacion:.2f}%")
    print("="*60)