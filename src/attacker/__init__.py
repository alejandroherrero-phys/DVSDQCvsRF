"""Eavesdropper (Eve) attack models."""

from .simple_intercept import PassiveBeamSplitterAttack
from .intercept_and_resend import SimpleInterceptAndResend

__all__ = ['PassiveBeamSplitterAttack', 'SimpleInterceptAndResend']
