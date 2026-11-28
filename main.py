#!/usr/bin/env python3
"""
Race Bib Recognition - Main Entry Point

Process race photos to detect and tag bib numbers using OCR and face recognition.
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from bib_recognition.processor import BibRecognitionProcessor


def main(argv=None):
    """Main entry point for the application"""
    parser = argparse.ArgumentParser(
        description='Process race photos to detect and tag bib numbers',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s /path/to/photos
  %(prog)s /path/to/photos --no-metadata
  %(prog)s /path/to/photos --min-face-confidence 0.9
  %(prog)s /path/to/photos --no-reid
        """
    )

    parser.add_argument(
        'directory',
        type=str,
        help='Directory containing race photos to process'
    )

    parser.add_argument(
        '--min-face-confidence',
        type=float,
        default=0.8,
        help='Minimum confidence for face detection (default: 0.8)'
    )

    parser.add_argument(
        '--min-bib-confidence',
        type=float,
        default=0.5,
        help='Minimum confidence for bib OCR (default: 0.5)'
    )

    parser.add_argument(
        '--no-reid',
        action='store_true',
        help='Disable person detection / body ReID fallback (face-only matching)'
    )

    parser.add_argument(
        '--min-person-confidence',
        type=float,
        default=0.6,
        help='Minimum confidence for person (body) detection (default: 0.6)'
    )

    parser.add_argument(
        '--face-match-threshold',
        type=float,
        default=0.4,
        help='Max face embedding cosine distance for a gallery match (default: 0.4)'
    )

    parser.add_argument(
        '--body-match-threshold',
        type=float,
        default=0.3,
        help='Max body ReID cosine distance for a gallery match (default: 0.3)'
    )

    parser.add_argument(
        '--no-metadata',
        action='store_true',
        help='Skip writing bib numbers to image metadata'
    )

    parser.add_argument(
        '--only-associated-bibs',
        action='store_true',
        help='Only write bib numbers associated with faces to metadata (exclude unassociated)'
    )

    parser.add_argument(
        '--bib-range',
        type=str,
        help='Only add bib numbers within the associated range to metadata. (ex. 3000-4000)'
    )

    parser.add_argument(
        '--overwrite-metadata',
        action='store_true',
        help='Overwrite existing metadata instead of appending to it'
    )

    # Implement later
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Print the results of each step in the process'
    )
    

    args = parser.parse_args(argv)

    start_time = datetime.now()

    # Validate directory
    image_dir = Path(args.directory)
    if not image_dir.exists():
        print(f"Error: Directory does not exist: {image_dir}")
        return 1

    if not image_dir.is_dir():
        print(f"Error: Path is not a directory: {image_dir}")
        return 1

    # Initialize processor
    print("Initializing Race Bib Recognition System...")
    print("="*60)
    processor = BibRecognitionProcessor(
        min_face_confidence=args.min_face_confidence,
        min_bib_confidence=args.min_bib_confidence,
        bib_range=args.bib_range,
        use_reid=not args.no_reid,
        min_person_confidence=args.min_person_confidence,
        face_match_threshold=args.face_match_threshold,
        body_match_threshold=args.body_match_threshold,
    )

    # Process directory
    try:
        result = processor.process_directory(
            str(image_dir),
            write_metadata=not args.no_metadata,
            include_all_detected_bibs=not args.only_associated_bibs,
            overwrite_metadata=args.overwrite_metadata
        )

        # Print final result
        print("\n" + "="*60)
        if result['success']:
            print("✓ Processing completed successfully!")
            print(f"Time elapsed: {datetime.now() - start_time}")
            return 0
        else:
            print("⚠ Processing completed with errors")
            if result.get('errors'):
                print(f"\nErrors encountered:")
                for error in result['errors']:
                    print(f"  - {error}")
            return 1

    except KeyboardInterrupt:
        print("\n\nProcessing interrupted by user")
        return 130

    except Exception as e:
        print(f"\n✗ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
