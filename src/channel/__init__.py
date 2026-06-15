"""Quantum channel impairment models."""

from .atmospheric_attenuation import AtmosphericAttenuation
from .coupling_and_geometric_loss import GeometricAndCouplingLoss
from .thermal_scintillation import ThermalScintillation
from .decoherence import QuantumDecoherence

__all__ = [
    'AtmosphericAttenuation',
    'GeometricAndCouplingLoss',
    'ThermalScintillation',
    'QuantumDecoherence'
]
