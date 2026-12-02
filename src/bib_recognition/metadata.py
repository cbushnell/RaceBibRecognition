"""
IPTC metadata reading and writing for image files
"""

import os
from pathlib import Path


def _as_text(value):
    """iptcinfo3 returns stored keywords as bytes; new ones are str. Compare them as text."""
    if isinstance(value, bytes):
        return value.decode('utf-8', 'replace')
    return str(value)


IPTC_RESOURCE_ID = 0x0404  # Photoshop image resource that holds the IPTC-IIM record


def has_iptc_block(image_path):
    """
    True if the JPEG has a real IPTC record (a Photoshop 0x0404 resource in an APP13 segment).

    iptcinfo3 falls back to scanning raw bytes for IPTC markers when there is none. In files whose
    APP13 holds only other resources (e.g. a thumbnail), that scan can pick up image bytes as a
    bogus dataset, which then breaks saving or gets written back as junk.
    """
    with open(image_path, 'rb') as fh:
        if fh.read(2) != b'\xff\xd8':
            return False
        while True:
            marker = fh.read(2)
            if len(marker) < 2 or marker[0] != 0xFF or marker[1] in (0xD9, 0xDA):
                return False
            length = int.from_bytes(fh.read(2), 'big')
            body = fh.read(length - 2)
            if marker[1] == 0xED and body.startswith(b'Photoshop 3.0\x00') and _has_resource(body[14:]):
                return True


def _has_resource(data, resource_id=IPTC_RESOURCE_ID):
    pos = 0
    while pos + 12 <= len(data) and data[pos:pos + 4] == b'8BIM':
        rid = int.from_bytes(data[pos + 4:pos + 6], 'big')
        name_len = data[pos + 6]
        pos += 7 + name_len + ((7 + name_len) % 2)  # Pascal name, padded to even length
        size = int.from_bytes(data[pos:pos + 4], 'big')
        if rid == resource_id:
            return True
        pos += 4 + size + (size % 2)
    return False


MAX_TEXT_DATASET = 2000  # largest IIM record-2 text field (caption/abstract)


def _is_junk(value):
    """A dataset value that is binary data far beyond any IIM text field's size limit."""
    if not isinstance(value, bytes) or len(value) <= MAX_TEXT_DATASET:
        return False
    try:
        value.decode('utf-8')
        return False
    except UnicodeDecodeError:
        return True


def _open_iptc(image_path):
    """
    IPTCInfo for a file, ignoring anything iptcinfo3's blind byte scan found outside a real IPTC record.

    Also drops oversized binary datasets: earlier versions wrote such scan junk back into files
    (sometimes as a caption), so loading and re-saving a file repairs it. Sets info.repaired.
    """
    from iptcinfo3 import IPTCData, IPTCInfo, UniqueList

    info = IPTCInfo(image_path, force=True)
    info.repaired = False
    if str(image_path).lower().endswith(('.jpg', '.jpeg')) and not has_iptc_block(image_path):
        info._data = IPTCData({'supplemental category': UniqueList(), 'keywords': UniqueList(),
                               'contact': UniqueList()})
        info.inp_charset = info.out_charset = None
    for key in [k for k, v in info._data.items() if _is_junk(v)]:
        del info._data[key]
        info.repaired = True
    return info


def repair_iptc(image_path):
    """Re-save a file whose IPTC record holds junk datasets. Returns True if it was rewritten."""
    info = _open_iptc(image_path)
    if not info.repaired:
        return False
    info.save()
    return True


def read_keywords(image_path):
    info = _open_iptc(image_path)
    return [_as_text(k) for k in (info['keywords'] or [])]


def update_bib_keywords(image_path, add=(), remove=()):
    """
    Add and remove specific keywords, leaving every other keyword untouched.

    Used by event runs, which only ever remove keywords they previously added themselves.

    Returns:
        (added, removed): keywords actually added (absent before) and actually removed,
        or None if the file could not be updated
    """
    try:
        info = _open_iptc(image_path)
        existing = [_as_text(k) for k in (info['keywords'] or [])]
        remove = {str(r) for r in remove}
        kept = [k for k in existing if k not in remove]
        removed = sorted({k for k in existing if k in remove})
        added = sorted({str(a) for a in add if a and str(a) not in kept})
        if not added and not removed and not info.repaired:
            return [], []
        info['keywords'] = kept + added
        info.save()
        return added, removed
    except Exception as e:
        print(f"    Error updating metadata of {Path(image_path).name}: {e}")
        return None


def write_bib_numbers_to_metadata(image_path, bib_numbers, metadata_field='keywords',
                                   backup=False, overwrite=False):
    """
    Write bib numbers to image IPTC metadata

    Args:
        image_path: Path to the image file
        bib_numbers: List of bib numbers to write (e.g., ['3278', '3289'])
        metadata_field: IPTC field to write to (default: 'keywords')
        backup: Create a backup before modifying (default: True)
        overwrite: Overwrite existing metadata in the field (default: False, appends instead)

    Returns:
        True if successful, False otherwise
    """
    try:
        import shutil

        # Create backup if requested
        if backup:
            backup_path = f"{image_path}.bak"
            if not os.path.exists(backup_path):
                shutil.copy2(image_path, backup_path)

        # Load IPTC info
        info = _open_iptc(image_path)

        # Prepare bib numbers as tags
        bib_tags = [str(bib) for bib in bib_numbers if bib]

        if not bib_tags:
            return False

        # Map metadata field names to IPTC field names
        field_mapping = {
            'keywords': 'keywords',
            'caption': 'caption/abstract',
            'subject': 'subject reference',
            'supplemental_category': 'supplemental category'
        }

        iptc_field = field_mapping.get(metadata_field, 'keywords')

        # Get existing data (stored keywords come back as bytes; compare as text)
        existing = [_as_text(v) for v in (info[iptc_field] or [])]
        if overwrite:
            info[iptc_field] = bib_tags
        else:
            # Keep existing order, append only tags not already present
            info[iptc_field] = existing + [t for t in dict.fromkeys(bib_tags) if t not in existing]

        # Save the modified IPTC data
        info.save()

        return True

    except Exception as e:
        print(f"    Error writing metadata to {Path(image_path).name}: {e}")
        return False


def read_bib_numbers_from_metadata(image_path, metadata_field='keywords'):
    """
    Read bib numbers from image IPTC metadata

    Args:
        image_path: Path to the image file
        metadata_field: IPTC field to read from (default: 'keywords')

    Returns:
        List of bib numbers found
    """
    try:
        info = _open_iptc(image_path)

        field_mapping = {
            'keywords': 'keywords',
            'caption': 'caption/abstract',
            'subject': 'subject reference',
            'supplemental_category': 'supplemental category'
        }

        iptc_field = field_mapping.get(metadata_field, 'keywords')

        # Get data from field
        if iptc_field == 'keywords':
            data = info['keywords'] if info['keywords'] else []
        elif iptc_field == 'caption/abstract':
            data = [info['caption/abstract']] if info['caption/abstract'] else []
        else:
            data = info[iptc_field] if info[iptc_field] else []

        # Extract bib numbers
        bib_numbers = []
        for item in data:
            item_str = str(item) if not isinstance(item, str) else item
            # Check if it's a number 
            if item_str.isdigit():
                # New format - just the number
                bib_numbers.append(item_str)

        return bib_numbers

    except Exception as e:
        print(f"    Error reading metadata from {Path(image_path).name}: {e}")
        return []


def cleanup_artifacts(image_dir):
    """
    Clean up artifact files (.bak, ~, .tmp) from the image directory

    Args:
        image_dir: Path to the images directory

    Returns:
        Number of files deleted
    """
    import glob

    artifact_patterns = ['*.bak', '*~', '*.tmp']
    deleted_count = 0

    for pattern in artifact_patterns:
        full_pattern = os.path.join(image_dir, pattern)
        for file_path in glob.glob(full_pattern):
            if os.path.isfile(file_path):
                try:
                    os.remove(file_path)
                    deleted_count += 1
                except Exception:
                    pass

    return deleted_count
