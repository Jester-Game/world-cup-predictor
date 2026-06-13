"""Contextual feature layer: per-match signals that may adjust the Dixon-Coles
baseline. Every feature is computed strictly from data available before the
match it describes (no leakage), and earns its place only by improving
out-of-sample calibration through the ablation harness.
"""
