"""
Helpers for interpreting pipeline results (kept free of model imports so tests stay light).
"""

import os


IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')


def list_images(image_dir):
    """Sorted image paths directly inside image_dir (case-insensitive extensions)."""
    return sorted(os.path.join(image_dir, f) for f in os.listdir(image_dir)
                  if f.lower().endswith(IMAGE_EXTENSIONS) and not f.startswith('.'))


def final_bibs(result, include_all_detected_bibs=True):
    """
    Bib numbers the pipeline tags an image with, mapped to where each came from.

    Sources (highest precedence first):
        'face' / 'body' / 'fused'  -- retroactive gallery match
        'associated'               -- OCR bib linked to a runner in this image
        'ocr'                      -- unassociated OCR text (only with include_all_detected_bibs)
    """
    bibs = {}
    if include_all_detected_bibs:
        for label in result.get('ocr_result', {}).get('<OCR_WITH_REGION>', {}).get('labels', []):
            if label.isdigit():
                bibs[label] = 'ocr'
    for assoc in result['associations']:
        if not assoc['bib_number']:
            continue
        if assoc.get('retroactive_match'):
            bibs[assoc['bib_number']] = assoc.get('match_source') or 'face'
        elif assoc.get('confidence', {}).get('is_confident', False):
            if bibs.get(assoc['bib_number']) in (None, 'ocr'):
                bibs[assoc['bib_number']] = 'associated'
    return bibs
