"""dars: deadline-aware real-time model serving.

One scheduler orders work from many sessions by slack to a deadline, cancels
work the user no longer wants, and records where every millisecond went.
Model workers (fake, speech, language, robot policy) sit behind one interface.
"""

__version__ = "0.1.0"
