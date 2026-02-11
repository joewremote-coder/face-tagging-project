"""
Face Recognition Tagging System - Reference DB Merger

Merges multiple reference databases into one master DB.
When the same person name exists in multiple sources, their face
embeddings are combined under one person record. Runs outlier
cleanup on the merged result.

Usage:
    python merge_reference_dbs.py --sources projects/kt_reference/faces.db projects/kt_lessfrequent/faces.db \
        --output projects/kt_master/faces.db \
        --face-crops-dir projects/kt_master/face_crops
"""

import argparse
import logging
import numpy as np
import os
import re
import shutil
import sys
import time
from pathlib import Path
from tqdm import tqdm

from database import FaceDatabase

logger = logging.getLogger(__name__)


def is_generic_name(name):
    """Check if a person name is a generic/placeholder name that should be filtered out.

    Detects:
    - color_object format (e.g. amber_bridge, crimson_tower) - all lowercase, underscore
    - color-object format (e.g. amber-bridge) - all lowercase, hyphen
    - GuestN, PullN, Bucket Pull N patterns
    """
    # color_object: two lowercase words joined by underscore
    if re.match(r'^[a-z]+_[a-z]+$', name):
        return True
    # color-object: two lowercase words joined by hyphen
    if re.match(r'^[a-z]+-[a-z]+$', name):
        return True
    # Guest1, Guest2, etc.
    if re.match(r'^Guest\s*\d+$', name, re.IGNORECASE):
        return True
    # Pull1, Pull2, etc.
    if re.match(r'^Pull\s*\d+$', name, re.IGNORECASE):
        return True
    # Bucket Pull 1, Bucket Pull 2, etc.
    if re.match(r'^Bucket\s+Pull\s+\d+$', name, re.IGNORECASE):
        return True
    return False


def merge_databases(args):
    """Merge multiple source DBs into one master."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('face_tagging.log'),
        ]
    )

    print("Reference DB Merger")
    print("=" * 50)
    print(f"Sources: {len(args.sources)}")
    for s in args.sources:
        print(f"  {s}")
    print(f"Output: {args.output}")
    print()

    # Validate sources
    for src in args.sources:
        if not os.path.isfile(src):
            print(f"Error: Source DB not found: {src}")
            sys.exit(1)

    if os.path.isfile(args.output) and not args.overwrite:
        print(f"Error: Output DB already exists: {args.output}")
        print("Use --overwrite to replace it.")
        sys.exit(1)

    # Create output directory
    output_dir = Path(args.output).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = Path(args.face_crops_dir)
    crops_dir.mkdir(parents=True, exist_ok=True)

    # Remove existing output DB if overwriting
    if os.path.isfile(args.output):
        os.unlink(args.output)
        # Also remove WAL/SHM files
        for ext in ['-wal', '-shm']:
            p = args.output + ext
            if os.path.isfile(p):
                os.unlink(p)

    # Initialize master DB
    master = FaceDatabase(args.output)
    master_cursor = master.conn.cursor()

    start_time = time.time()
    total_people_merged = 0
    total_faces_copied = 0
    total_faces_added_to_existing = 0
    crop_counter = 0

    # Track person names -> master person_id
    name_to_pid = {}

    for src_path in args.sources:
        src_name = Path(src_path).parent.name
        print(f"\nMerging: {src_path} ({src_name})")
        print("-" * 50)

        src = FaceDatabase(src_path)
        src_cursor = src.conn.cursor()

        # Get all people with faces
        src_cursor.execute("""
            SELECT person_id, name, total_appearances
            FROM people WHERE total_appearances > 0
            ORDER BY name
        """)
        people = src_cursor.fetchall()
        print(f"  People with faces: {len(people)}")

        skipped_generic = 0
        for person in tqdm(people, desc=f"  {src_name}", unit="person"):
            person_name = person['name']
            src_pid = person['person_id']

            # Filter out generic/placeholder names
            if args.filter_generics and is_generic_name(person_name):
                skipped_generic += 1
                continue

            # Get all faces for this person
            src_cursor.execute("""
                SELECT f.face_id, f.image_id, f.bbox_x1, f.bbox_y1, f.bbox_x2, f.bbox_y2,
                       f.embedding, f.detection_confidence, f.face_crop_path,
                       i.filepath, i.width, i.height
                FROM faces f
                JOIN images i ON f.image_id = i.image_id
                WHERE f.person_id = ?
            """, (src_pid,))
            faces = src_cursor.fetchall()

            if not faces:
                continue

            # Get or create person in master
            if person_name in name_to_pid:
                master_pid = name_to_pid[person_name]
                total_faces_added_to_existing += len(faces)
            else:
                master_cursor.execute("INSERT INTO people (name) VALUES (?)", (person_name,))
                master_pid = master_cursor.lastrowid
                name_to_pid[person_name] = master_pid
                total_people_merged += 1

            # Copy faces
            for face in faces:
                # Add image if not already there
                filepath = face['filepath']
                master_cursor.execute("SELECT image_id FROM images WHERE filepath = ?", (filepath,))
                img_row = master_cursor.fetchone()
                if img_row:
                    master_image_id = img_row[0]
                else:
                    master_cursor.execute(
                        """INSERT INTO images (filepath, filename, width, height, processing_status)
                           VALUES (?, ?, ?, ?, 'completed')""",
                        (filepath, Path(filepath).name, face['width'], face['height'])
                    )
                    master_image_id = master_cursor.lastrowid

                # Copy face crop if it exists
                new_crop_path = None
                if face['face_crop_path'] and os.path.isfile(face['face_crop_path']):
                    crop_ext = Path(face['face_crop_path']).suffix
                    new_crop_name = f"merged_{crop_counter}{crop_ext}"
                    new_crop_path = str(crops_dir / new_crop_name)
                    shutil.copy2(face['face_crop_path'], new_crop_path)
                    crop_counter += 1

                # Insert face record
                master_cursor.execute(
                    """INSERT INTO faces (image_id, person_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                                          center_x, center_y, face_width, face_height,
                                          embedding, detection_confidence, face_crop_path)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (master_image_id, master_pid,
                     face['bbox_x1'], face['bbox_y1'], face['bbox_x2'], face['bbox_y2'],
                     (face['bbox_x1'] + face['bbox_x2']) // 2,
                     (face['bbox_y1'] + face['bbox_y2']) // 2,
                     face['bbox_x2'] - face['bbox_x1'],
                     face['bbox_y2'] - face['bbox_y1'],
                     face['embedding'],  # Already a blob, copy directly
                     face['detection_confidence'],
                     new_crop_path)
                )
                total_faces_copied += 1

        master.conn.commit()
        src.close()
        print(f"  Done: {len(people)} people processed")
        if skipped_generic > 0:
            print(f"  Filtered out {skipped_generic} generic names")

    # Update appearance counts
    master_cursor.execute("""
        UPDATE people SET total_appearances = (
            SELECT COUNT(*) FROM faces WHERE faces.person_id = people.person_id
        )
    """)
    master.conn.commit()

    print(f"\n{'=' * 50}")
    print(f"Merge complete: {total_people_merged} people, {total_faces_copied} faces")
    if total_faces_added_to_existing > 0:
        print(f"  ({total_faces_added_to_existing} faces added to existing people from overlap)")

    # Outlier cleanup
    if args.cleanup:
        print("\nCleaning up outliers...")
        master_cursor.execute("SELECT person_id, name FROM people WHERE total_appearances > 0")
        all_people = master_cursor.fetchall()
        total_removed = 0

        for person in all_people:
            pid = person['person_id']
            master_cursor.execute("SELECT face_id, embedding FROM faces WHERE person_id = ?", (pid,))
            rows = master_cursor.fetchall()
            if len(rows) < 5:
                continue

            embeddings = np.array([master.load_embedding(r['embedding']) for r in rows])
            face_ids = [r['face_id'] for r in rows]

            centroid = embeddings.mean(axis=0)
            centroid = centroid / np.linalg.norm(centroid)

            removed = 0
            for i, emb in enumerate(embeddings):
                norm_emb = emb / np.linalg.norm(emb)
                sim = float(np.dot(centroid, norm_emb))
                if sim < args.cleanup_threshold:
                    master_cursor.execute("UPDATE faces SET person_id = NULL WHERE face_id = ?",
                                          (face_ids[i],))
                    removed += 1

            if removed > 0:
                tqdm.write(f"  {person['name']}: removed {removed}/{len(rows)} outliers")
                total_removed += removed

        # Update counts
        master_cursor.execute("""
            UPDATE people SET total_appearances = (
                SELECT COUNT(*) FROM faces WHERE faces.person_id = people.person_id
            )
        """)
        master.conn.commit()
        print(f"Total outliers removed: {total_removed}")

    # Remove people with zero faces after cleanup
    master_cursor.execute("DELETE FROM people WHERE total_appearances = 0")
    master.conn.commit()

    elapsed = time.time() - start_time
    stats = master.get_processing_stats()

    print(f"\n{'=' * 50}")
    print("Master Reference DB Ready")
    print(f"{'=' * 50}")
    print(f"People: {stats['total_people']}")
    print(f"Total faces: {stats['total_faces']}")
    print(f"Images: {stats['total_images']}")
    print(f"Time: {elapsed:.0f}s")

    master.log_operation('merge_reference', 'success',
                         f'Merged {len(args.sources)} DBs: {stats["total_people"]} people, '
                         f'{stats["total_faces"]} faces')
    master.close()


def main():
    parser = argparse.ArgumentParser(description='Merge multiple reference DBs into one master')
    parser.add_argument('--sources', nargs='+', required=True,
                        help='Source database paths to merge')
    parser.add_argument('--output', required=True,
                        help='Output master database path')
    parser.add_argument('--face-crops-dir', default='face_crops',
                        help='Where to copy face crops (default: face_crops/)')
    parser.add_argument('--overwrite', action='store_true',
                        help='Overwrite output DB if it exists')
    parser.add_argument('--cleanup', action='store_true', default=True,
                        help='Run outlier cleanup after merge (default: True)')
    parser.add_argument('--no-cleanup', dest='cleanup', action='store_false',
                        help='Skip outlier cleanup')
    parser.add_argument('--cleanup-threshold', type=float, default=0.4,
                        help='Similarity threshold for outlier removal (default: 0.4)')
    parser.add_argument('--filter-generics', action='store_true', default=True,
                        help='Filter out generic/placeholder names (default: True)')
    parser.add_argument('--no-filter-generics', dest='filter_generics', action='store_false',
                        help='Include all names, even generic placeholders')
    args = parser.parse_args()
    merge_databases(args)


if __name__ == '__main__':
    main()
