"""
Helpers for interpreting pipeline results (kept free of model imports so tests stay light).
"""

import os


IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')


def list_images(image_dir):
    """Sorted image paths directly inside image_dir (case-insensitive extensions)."""
    return sorted(os.path.join(image_dir, f) for f in os.listdir(image_dir)
                  if f.lower().endswith(IMAGE_EXTENSIONS) and not f.startswith('.'))


def exif_orientation(image):
    """EXIF orientation tag of a PIL image (1 = upright / not set)."""
    try:
        return int(image.getexif().get(0x0112, 1))
    except Exception:
        return 1


def ocr_labels(result):
    """Raw OCR labels of a record (new 'ocr_labels' key, or the legacy Florence-2 shaped dict)."""
    if 'ocr_labels' in result:
        return result['ocr_labels']
    return result.get('ocr_result', {}).get('<OCR_WITH_REGION>', {}).get('labels', [])


def parse_bib_list(text):
    """'2025, 2026' -> {'2025', '2026'} (None/empty -> empty set)."""
    return {t.strip() for t in (text or '').split(',') if t.strip()}


def without_bibs(record, excluded):
    """
    Shallow copy of a detection record with excluded bib numbers dropped from its OCR output.

    Applied at matching time, so it also covers records already stored in a cache or event
    (no re-detection), and an excluded number can neither tag a photo nor seed a gallery identity.
    """
    if not excluded:
        return record
    out = {**record, 'bib_boxes': [b for b in record['bib_boxes'] if b['number'] not in excluded]}
    if 'ocr_labels' in record:
        out['ocr_labels'] = [label for label in record['ocr_labels'] if label not in excluded]
    return out


def without_zero_led_labels(record):
    """Copy of a record whose raw OCR labels starting with 0 are dropped (--leading-zero-misread)."""
    return {**record, 'ocr_labels': [label for label in ocr_labels(record) if not label.startswith('0')]}


def final_bibs(result, include_all_detected_bibs=True):
    """
    Bib numbers the pipeline tags an image with, mapped to where each came from.

    Sources (highest precedence first):
        'face' / 'body' / 'fused'  -- retroactive gallery match
        'associated'               -- OCR bib linked to a runner in this image
        'ocr'                      -- unassociated OCR text (only with include_all_detected_bibs)
    """
    bibs = {}
    # Fragments relabelled to the full bib (matching.resolve_partial_reads) are not tagged themselves
    partial = {a['partial_read'] for a in result['associations'] if a.get('partial_read')}
    if include_all_detected_bibs:
        for label in ocr_labels(result):
            if label.isdigit() and label not in partial:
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
