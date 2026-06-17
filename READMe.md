# Urban FSO Direct Quantum Channel Simulation

> **Status: Work in Progress (WIP). EARLY STAGE**

## Overview
This repository provides an interactive simulation of a Direct Quantum Channel (DQC) over Free Space Optics (FSO) in an urban environment. It models the physical layer perturbations and security.

## Interactive Exploration
You will not need to read the source code to explore this project. The simulation will be fully accessible through interactive Jupyter Notebooks.

## PROJECT STATUS

### IMPLEMENTED FEATURES

Transmitter (Alice):
    Direct polarization encoding
    Temporal redundancy (repetition factor)
    Poisson-distributed photon emission
    Decoy state insertion

FSO Channel:
    Geometric and atmospheric attenuation
    Hardware coupling losses
    Quantum phase decoherence (bit-flips)

Receiver (Bob):
    Single-photon detector efficiency
    Simulated dark counts
    Random basis measurement

Classical Link:
    Basis sifting
    Decoy state arrival statistics
    Bitstream recovery via majority voting

Simulation Environment:
    Sequential execution pipeline
    Parametric sweep engine for benchmarks
    Matplotlib visualizations
    Interactive Jupyter Notebook

## MISSING FEATURES (WIP)

### Theoretical guide.

### Security & Adversary:
    Pre-decoding decoy state verification
    Intercept-and-resend attacks
    Beam-splitting attacks
    Information leakage quantification

### Further benchmarks implementation.

Advanced infrastructure and noise sources.



