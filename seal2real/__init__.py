"""Seal2Real: Prompt Prior Learning on Diffusion Model for Unsupervised
Document Seal Data Generation and Realisation.

Paper: arXiv:2310.00546 (Mingfu Yan, Jiancheng Huang, Shifeng Chen).

Layout
------
- ``losses``        Eq.1 - Eq.6, one function per equation (torch only)
- ``config``        YAML loading + validation (rejects unknown keys)
- ``stage1_prompt_learning``  Eq.1 (prompts, theta frozen) + Eq.2 (theta)
- ``stage2_forger``           Eq.3 - Eq.6, three-phase schedule
- ``inference``               prompt sampling / forger application
- ``models``        forger U-Net, multi-layer VGG (Eq.4), SD backends
- ``data``          datasets + traditional seal synthesis
- ``downstream``    segmentation / authenticity / OCR used for Table 2

See README.md for the paper-equation-to-code map and the list of explicit
deviations (OCR backend, assumed hyper-parameters).
"""
__version__ = "0.3.0"
