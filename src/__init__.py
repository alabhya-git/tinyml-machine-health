"""TinyML Motor Condition Monitoring - host-side Python package.

Sub-packages
------------
data             synthetic vibration simulator, CSV dataset I/O, session splits
dsp              reference feature extraction (mirrored bit-for-bit in firmware)
models           Keras classifier, TFLite conversion, INT8 reference engine
anomaly          K-means distance anomaly detector
inference        streaming windowing, decision smoothing, end-to-end monitor
serial_protocol  ESP32 <-> laptop line protocol parser and threaded reader
"""
