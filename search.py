"""
Face Recognition Tagging System - Search and Export

Search for all images containing a specific person.
Export results to CSV, optionally create annotated images.
"""

import argparse
import csv
import cv2
import logging
import os
from pathlib import Path

from database import FaceDatabase

logger = logging.getLogger(__name__)


def list_people(db):
    """List all tagged people."""
    cursor = db.conn.cursor()
    cursor.execute("""
        SELECT p.person_id, p.name, p.total_appearances
        FROM people p
        ORDER BY p.total_appearances DESC
    """)
    people = cursor.fetchall()

    if not people:
        print("No tagged people found.")
        return

    print(f"\nTagged People ({len(people)} total)")
    print("-" * 45)
    print(f"{'Name':<30} {'Appearances':>10}")
    print("-" * 45)
    for p in people:
        print(f"{p['name']:<30} {p['total_appearances']:>10}")
    print("-" * 45)


def search_person(db, name):
    """Search for a person by name and return matching face records."""
    cursor = db.conn.cursor()

    # Find person
    cursor.execute("SELECT person_id, name, total_appearances FROM people WHERE name = ?",
                   (name,))
    person = cursor.fetchone()

    if person is None:
        # Try partial match
        cursor.execute("SELECT person_id, name, total_appearances FROM people WHERE name LIKE ?",
                       (f'%{name}%',))
        matches = cursor.fetchall()
        if matches:
            print(f"No exact match for '{name}'. Did you mean:")
            for m in matches:
                print(f"  - {m['name']} ({m['total_appearances']} appearances)")
            return None, []
        print(f"No person found matching '{name}'")
        return None, []

    print(f"  Found person_id: {person['person_id']}")

    # Get all face records for this person
    cursor.execute("""
        SELECT f.face_id, f.bbox_x1, f.bbox_y1, f.bbox_x2, f.bbox_y2,
               f.detection_confidence, f.face_crop_path,
               i.filepath, i.filename, i.date_taken
        FROM faces f
        JOIN images i ON f.image_id = i.image_id
        WHERE f.person_id = ?
        ORDER BY i.filename
    """, (person['person_id'],))
    results = cursor.fetchall()

    return person, results


def export_csv(results, person_name, output_path):
    """Export search results to CSV."""
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image_path', 'person_name', 'bbox_x1', 'bbox_y1',
                         'bbox_x2', 'bbox_y2', 'detection_confidence', 'image_date'])
        for r in results:
            writer.writerow([
                r['filepath'], person_name,
                r['bbox_x1'], r['bbox_y1'], r['bbox_x2'], r['bbox_y2'],
                f"{r['detection_confidence']:.3f}",
                r['date_taken'] or ''
            ])
    print(f"  Saved {len(results)} rows to {output_path}")


def create_annotated_images(results, person_name, output_dir):
    """Create copies of images with bounding boxes drawn around the matched face."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Group results by image
    images = {}
    for r in results:
        fp = r['filepath']
        if fp not in images:
            images[fp] = {'filename': r['filename'], 'faces': []}
        images[fp]['faces'].append(r)

    saved = 0
    for filepath, data in images.items():
        img = cv2.imread(filepath)
        if img is None:
            logger.warning("Could not load image: %s", filepath)
            continue

        for face in data['faces']:
            x1, y1, x2, y2 = face['bbox_x1'], face['bbox_y1'], face['bbox_x2'], face['bbox_y2']
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(img, person_name, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        safe_name = person_name.replace(' ', '_')
        output_file = out_path / f"{safe_name}_{data['filename']}"
        cv2.imwrite(str(output_file), img)
        saved += 1

    print(f"  Saved {saved} annotated images to {output_dir}/")


def export_person_to_folder(results, person_name, output_dir):
    """Create symlinks to original images in a person-named folder.

    Args:
        results: Face records with filepath/filename from search_person()
        person_name: Name of the person
        output_dir: Base export directory
    """
    safe_name = person_name.replace(' ', '_')
    person_dir = Path(output_dir) / safe_name
    person_dir.mkdir(parents=True, exist_ok=True)

    # Get unique images (a person may have multiple faces in one image)
    seen = set()
    linked = 0
    for r in results:
        filepath = r['filepath']
        if filepath in seen:
            continue
        seen.add(filepath)

        src = Path(filepath)
        if not src.exists():
            logger.warning("Source image not found: %s", filepath)
            continue

        # Prefix with parent folder name to avoid collisions across date folders
        parent_name = src.parent.name
        link_name = f"{parent_name}_{src.name}"
        link_path = person_dir / link_name

        if link_path.exists() or link_path.is_symlink():
            continue

        os.symlink(src.resolve(), link_path)
        linked += 1

    return linked


def export_all_to_folders(db, output_dir):
    """Export all tagged people to person-named folders with symlinks."""
    cursor = db.conn.cursor()
    cursor.execute("""
        SELECT p.person_id, p.name, p.total_appearances
        FROM people p
        ORDER BY p.total_appearances DESC
    """)
    people = cursor.fetchall()

    if not people:
        print("No tagged people found.")
        return

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"\nExporting {len(people)} people to {output_dir}/")
    print("-" * 50)

    total_linked = 0
    for person in people:
        _, results = search_person(db, person['name'])
        if not results:
            continue
        linked = export_person_to_folder(results, person['name'], output_dir)
        total_linked += linked
        unique_images = len(set(r['filepath'] for r in results))
        print(f"  {person['name']:<30} {unique_images} images ({linked} new links)")

    print("-" * 50)
    print(f"Total: {total_linked} symlinks created in {output_dir}/")


def main():
    parser = argparse.ArgumentParser(
        description='Face Search - Find all images containing a specific person'
    )
    parser.add_argument('--db', default='faces.db',
                        help='Database path (default: faces.db)')
    parser.add_argument('--name', type=str,
                        help='Person name to search for')
    parser.add_argument('--output-csv', default='search_results.csv',
                        help='Save results to CSV (default: search_results.csv)')
    parser.add_argument('--annotate', action='store_true',
                        help='Create annotated copies of images with faces highlighted')
    parser.add_argument('--output-dir', default='search_results',
                        help='Directory for annotated images (default: search_results/)')
    parser.add_argument('--show-stats', action='store_true',
                        help='Show detailed statistics')
    parser.add_argument('--list-people', action='store_true',
                        help='List all tagged people (ignores --name)')
    parser.add_argument('--export-folders', action='store_true',
                        help='Export original images as symlinks into person-named folders')
    parser.add_argument('--export-all', action='store_true',
                        help='Export all tagged people to folders (ignores --name)')
    parser.add_argument('--export-dir', default='exported_people',
                        help='Base directory for exported folders (default: exported_people/)')
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('face_tagging.log'),
        ]
    )

    db = FaceDatabase(args.db)

    if args.list_people:
        list_people(db)
        db.close()
        return

    if args.export_all:
        export_all_to_folders(db, args.export_dir)
        db.close()
        return

    if not args.name:
        print("Please specify --name, --list-people, or --export-all")
        db.close()
        return

    print(f"Face Search: {args.name}")
    print("=" * (14 + len(args.name)))
    print(f"Database: {args.db}")
    print(f"\nSearching for: {args.name}")

    person, results = search_person(db, args.name)
    if person is None:
        db.close()
        return

    # Print summary
    print(f"\nResults:")
    print(f"  Total appearances: {len(results)} images")

    dates = [r['date_taken'] for r in results if r['date_taken']]
    if dates:
        print(f"  Date range: {min(dates)} to {max(dates)}")

    if results:
        avg_conf = sum(r['detection_confidence'] for r in results) / len(results)
        print(f"  Average confidence: {avg_conf:.3f}")

    if args.show_stats:
        stats = db.get_processing_stats()
        print(f"\n  Database totals:")
        print(f"    Images: {stats['total_images']}")
        print(f"    Faces: {stats['total_faces']}")
        print(f"    People: {stats['total_people']}")

    # Export CSV
    print(f"\nSaving results to: {args.output_csv}")
    export_csv(results, args.name, args.output_csv)

    # Export to folder
    if args.export_folders:
        print(f"\nExporting to folder: {args.export_dir}/{args.name.replace(' ', '_')}/")
        linked = export_person_to_folder(results, args.name, args.export_dir)
        print(f"  Created {linked} symlinks")

    # Annotated images
    if args.annotate:
        print(f"\nCreating annotated images in: {args.output_dir}/")
        create_annotated_images(results, args.name, args.output_dir)
    else:
        print(f"\nAnnotations: --annotate flag not set")
        print(f"To create highlighted images, run:")
        print(f'  python search.py --name "{args.name}" --annotate --output-dir ./results')

    db.close()


if __name__ == '__main__':
    main()
