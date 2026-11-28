"""
Race Bib Recognition Package

A system for detecting and identifying race bib numbers in photos using:
- EasyOCR for bib number detection
- InsightFace for face recognition
- torchvision person detection + OSNet body re-identification as a fallback
- Confidence-based bib number tracking
"""

__version__ = "1.0.0"
