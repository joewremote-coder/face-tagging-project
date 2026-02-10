"""
Face Recognition Tagging System - Reference DB Builder

Builds a reference database from a folder structure where each subfolder
is named after a person and contains their images. Uses the largest face
in each image as that person, with outlier cleanup at the end.

Expected structure:
    input_dir/
        Category1/
            Person_Name/
                image1.jpg
                image2.jpg
        Category2/
            Another_Person/
                ...

Or flat:
    input_dir/
        Person_Name/
            image1.jpg
"""

import argparse
import cv2
import logging
import numpy as np
import os
import sys
import time
from pathlib import Path
from tqdm import tqdm

from database import FaceDatabase
from process_images import init_insightface, save_face_crop, IMAGE_EXTENSIONS

logger = logging.getLogger(__name__)


def discover_person_folders(input_dir):
    """Find person folders: dirs that contain image subfolders (face, body, etc.)
    or images directly.

    Handles structures like:
        Category/Person_Name/face/*.jpg  (nested with image-type subfolders)
        Category/Person_Name/*.jpg       (flat)
        Person_Name/*.jpg                (flat, no category)

    Returns list of (person_name, [image_paths]) tuples.
    """
    people = {}
    input_path = Path(input_dir)
    # Known sub-categories that are NOT person names
    non_person_dirs = {'body', 'face', 'full_group', 'full_solo', 'full group',
                       'head', 'torso', 'closeup', 'group', 'solo'}

    for img_file in sorted(input_path.rglob('*')):
        if not img_file.is_file() or img_file.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        # Walk up from the image to find the person-level folder
        rel = img_file.relative_to(input_path)
        parts = rel.parts[:-1]  # directory parts (exclude filename)

        # Find the person name: the deepest dir that isn't a known sub-category
        person_name = None
        for part in reversed(parts):
            if part.lower() not in non_person_dirs:
                person_name = part.replace('_', ' ')
                break

        if person_name:
            if person_name not in people:
                people[person_name] = []
            people[person_name].append(str(img_file))

    # Sort by name, return as list of tuples
    return sorted(people.items())


def build_reference(args):
    """Main reference DB builder."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('face_tagging.log'),
        ]
    )

    print("Reference DB Builder")
    print("=" * 40)
    print(f"Input: {args.input_dir}")
    print(f"Database: {args.db}")

    # Discover person folders
    people = discover_person_folders(args.input_dir)
    if not people:
        print("No person folders with images found.")
        return

    total_images = sum(len(img_list) for _, img_list in people)

    print(f"Found {len(people)} people, {total_images} total images")
    print("-" * 40)
    for name, img_list in people:
        print(f"  {name:30s} {len(img_list):>5d} images")
    print("-" * 40)

    # Initialize
    face_app = init_insightface()
    db = FaceDatabase(args.db)
    crops_dir = Path(args.face_crops_dir)
    crops_dir.mkdir(parents=True, exist_ok=True)

    total_faces_saved = 0
    start_time = time.time()

    for person_name, image_paths in people:
        print(f"\nProcessing: {person_name}")
        images = [Path(p) for p in image_paths]

        # Create or get person record
        cursor = db.conn.cursor()
        cursor.execute("SELECT person_id FROM people WHERE name = ?", (person_name,))
        row = cursor.fetchone()
        if row:
            person_id = row['person_id']
            print(f"  Using existing person_id={person_id}")
        else:
            cursor.execute("INSERT INTO people (name) VALUES (?)", (person_name,))
            person_id = cursor.lastrowid
            db.conn.commit()
            print(f"  Created person_id={person_id}")

        person_faces = 0

        for img_path in tqdm(images, desc=f"  {person_name}", unit="img"):
            try:
                filepath = str(img_path.resolve())

                # Skip already processed
                existing = db.get_image_by_path(filepath)
                if existing and existing['processing_status'] == 'completed':
                    continue

                img = cv2.imread(filepath)
                if img is None:
                    continue

                img_h, img_w = img.shape[:2]

                # Add image record
                if existing:
                    image_id = existing['image_id']
                else:
                    image_id = db.add_image(filepath, img_w, img_h)

                # Detect faces
                faces = face_app.get(img)
                if not faces:
                    db.update_image_status(image_id, 'completed', 0)
                    continue

                # Pick the largest face (most likely the named person)
                best_face = max(faces, key=lambda f: (f.bbox[3] - f.bbox[1]) * (f.bbox[2] - f.bbox[0]))
                bbox = best_face.bbox.astype(int)
                x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                face_height = y2 - y1

                # Skip tiny faces
                if face_height < args.min_face_height:
                    db.update_image_status(image_id, 'completed', 0)
                    continue

                # Save face crop
                crop_path = None
                crop_filename = f"{img_path.stem}_face_{total_faces_saved}.jpg"
                crop_path = str(crops_dir / crop_filename)
                save_face_crop(img, (x1, y1, x2, y2), crop_path)

                # Store face linked to person
                face_id = db.add_face(
                    image_id=image_id,
                    bbox=(x1, y1, x2, y2),
                    embedding=best_face.normed_embedding,
                    confidence=float(best_face.det_score),
                    face_crop_path=crop_path,
                )

                # Link face to person
                cursor.execute("UPDATE faces SET person_id = ? WHERE face_id = ?",
                               (person_id, face_id))

                db.update_image_status(image_id, 'completed', 1)
                total_faces_saved += 1
                person_faces += 1

            except Exception as e:
                logger.error("Error processing %s: %s", img_path.name, e)

        db.conn.commit()
        print(f"  {person_name}: {person_faces} faces saved")

    # Update appearance counts
    cursor = db.conn.cursor()
    cursor.execute("""
        UPDATE people SET total_appearances = (
            SELECT COUNT(*) FROM faces WHERE faces.person_id = people.person_id
        )
    """)
    db.conn.commit()

    # Outlier cleanup: remove faces too dissimilar to the person's centroid
    if args.cleanup:
        print("\nCleaning up outliers...")
        cursor.execute("SELECT person_id, name FROM people WHERE total_appearances > 0")
        all_people = cursor.fetchall()
        total_removed = 0

        for person in all_people:
            pid = person['person_id']
            cursor.execute("SELECT face_id, embedding FROM faces WHERE person_id = ?", (pid,))
            rows = cursor.fetchall()
            if len(rows) < 5:
                continue

            embeddings = np.array([db.load_embedding(r['embedding']) for r in rows])
            face_ids = [r['face_id'] for r in rows]

            # Compute centroid
            centroid = embeddings.mean(axis=0)
            centroid = centroid / np.linalg.norm(centroid)

            # Find outliers
            removed = 0
            for i, emb in enumerate(embeddings):
                norm_emb = emb / np.linalg.norm(emb)
                sim = float(np.dot(centroid, norm_emb))
                if sim < args.cleanup_threshold:
                    cursor.execute("UPDATE faces SET person_id = NULL WHERE face_id = ?",
                                   (face_ids[i],))
                    removed += 1

            if removed > 0:
                tqdm.write(f"  {person['name']}: removed {removed}/{len(rows)} outliers")
                total_removed += removed

        # Update counts again
        cursor.execute("""
            UPDATE people SET total_appearances = (
                SELECT COUNT(*) FROM faces WHERE faces.person_id = people.person_id
            )
        """)
        db.conn.commit()
        print(f"Total outliers removed: {total_removed}")

    elapsed = time.time() - start_time

    # Final stats
    stats = db.get_processing_stats()
    print(f"\n{'=' * 40}")
    print("Reference DB Complete")
    print(f"{'=' * 40}")
    print(f"People: {stats['total_people']}")
    print(f"Total faces: {stats['total_faces']}")
    print(f"Images processed: {stats['total_images']}")
    print(f"Time: {elapsed:.0f}s ({total_images / max(elapsed, 1):.1f} img/s)")

    db.log_operation('build_reference', 'success',
                     f'Built reference DB: {stats["total_people"]} people, '
                     f'{stats["total_faces"]} faces from {total_images} images')
    db.close()


def main():
    parser = argparse.ArgumentParser(
        description='Build a reference DB from person-named folders'
    )
    parser.add_argument('--input-dir', required=True,
                        help='Root directory with person subfolders')
    parser.add_argument('--db', default='faces.db',
                        help='Database path (default: faces.db)')
    parser.add_argument('--face-crops-dir', default='face_crops',
                        help='Where to save face crops (default: face_crops/)')
    parser.add_argument('--min-face-height', type=int, default=50,
                        help='Minimum face height in pixels (default: 50)')
    parser.add_argument('--cleanup', action='store_true', default=True,
                        help='Remove outlier faces after processing (default: True)')
    parser.add_argument('--no-cleanup', dest='cleanup', action='store_false',
                        help='Skip outlier cleanup')
    parser.add_argument('--cleanup-threshold', type=float, default=0.4,
                        help='Similarity threshold for outlier removal (default: 0.4)')
    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"Error: Directory not found: {args.input_dir}")
        sys.exit(1)

    build_reference(args)


if __name__ == '__main__':
    main()
