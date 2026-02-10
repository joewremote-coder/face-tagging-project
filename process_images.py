"""
Face Recognition Tagging System - Image Processing Pipeline

Detects faces in images using InsightFace, applies position/size filtering
for stage shots, extracts embeddings, and stores results in the database.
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

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}


def setup_logging():
    """Configure logging to console and file."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('face_tagging.log'),
        ]
    )


def init_insightface():
    """Initialize InsightFace model."""
    from insightface.app import FaceAnalysis

    print("Initializing InsightFace...")
    app = FaceAnalysis(providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    app.prepare(ctx_id=0, det_size=(640, 640))
    print("  Loaded models")
    return app


def filter_stage_faces(faces, y_min=700, y_max=1050, x_min=1000,
                       face_height_min=140, apply_filter=True):
    """
    Filter to keep only faces matching position/size criteria.
    Designed for stage shots but configurable for other scenarios.

    Args:
        faces: List of face objects from InsightFace
        y_min: Minimum Y center position (default: 700 for stage)
        y_max: Maximum Y center position (default: 1050 for stage)
        x_min: Minimum X center position (default: 1000 to exclude far left)
        face_height_min: Minimum face height in pixels (default: 140)
        apply_filter: If False, return all faces (default: True)

    Returns:
        List of filtered face objects
    """
    if not apply_filter:
        return list(faces)

    filtered = []
    for face in faces:
        bbox = face.bbox.astype(int)
        center_y = (bbox[1] + bbox[3]) // 2
        center_x = (bbox[0] + bbox[2]) // 2
        height = bbox[3] - bbox[1]

        if (y_min < center_y < y_max and
                height > face_height_min and
                center_x > x_min):
            filtered.append(face)

    return filtered


def save_face_crop(img, bbox, output_path, padding=30):
    """Save a cropped face image with padding.

    Args:
        img: Full image (numpy array)
        bbox: Bounding box (x1, y1, x2, y2)
        output_path: Where to save the crop
        padding: Pixels of padding around the face
    """
    x1, y1, x2, y2 = bbox
    y1_pad = max(0, y1 - padding)
    y2_pad = min(img.shape[0], y2 + padding)
    x1_pad = max(0, x1 - padding)
    x2_pad = min(img.shape[1], x2 + padding)

    crop = img[y1_pad:y2_pad, x1_pad:x2_pad]
    cv2.imwrite(str(output_path), crop)


def find_images(input_dir, recursive=False):
    """Find all image files in a directory."""
    input_path = Path(input_dir)
    images = []
    search = input_path.rglob if recursive else input_path.glob
    for ext in IMAGE_EXTENSIONS:
        images.extend(search(f'*{ext}'))
        images.extend(search(f'*{ext.upper()}'))
    return sorted(set(images))


def process_images(args):
    """Main processing pipeline."""
    setup_logging()

    print("Processing Images: Face Detection Pipeline")
    print("=" * 42)
    print(f"Database: {args.db}")
    print(f"Input directory: {args.input_dir}")

    # Initialize database
    db = FaceDatabase(args.db)

    # Find images
    all_images = find_images(args.input_dir, recursive=args.recursive)
    if not all_images:
        print(f"No images found in {args.input_dir}")
        db.close()
        return

    # Filter already processed if resuming
    if args.resume:
        unprocessed = []
        for img_path in all_images:
            existing = db.get_image_by_path(str(img_path.resolve()))
            if existing is None or existing['processing_status'] == 'pending':
                unprocessed.append(img_path)
        print(f"Found {len(all_images)} images ({len(unprocessed)} unprocessed)")
        images_to_process = unprocessed
    else:
        print(f"Found {len(all_images)} images")
        images_to_process = all_images

    if not images_to_process:
        print("All images already processed. Use without --resume to reprocess.")
        db.close()
        return

    # Create face crops directory
    crops_dir = Path(args.face_crops_dir)
    crops_dir.mkdir(exist_ok=True)

    # Initialize InsightFace
    face_app = init_insightface()

    # Filter settings
    filter_enabled = not args.no_filter
    if filter_enabled:
        print(f"Filter: y=[{args.y_min},{args.y_max}] x>{args.x_min} height>{args.face_height_min}")
    else:
        print("Filter: DISABLED (detecting all faces)")

    # Process in batches
    total_faces_saved = 0
    total_images_processed = 0
    total_faces_detected = 0
    start_time = time.time()

    num_batches = (len(images_to_process) + args.batch_size - 1) // args.batch_size

    for batch_idx in range(num_batches):
        batch_start = batch_idx * args.batch_size
        batch_end = min(batch_start + args.batch_size, len(images_to_process))
        batch = images_to_process[batch_start:batch_end]

        print(f"\nProcessing batch {batch_idx + 1}/{num_batches} ({len(batch)} images)")

        for img_path in tqdm(batch, desc=f"Batch {batch_idx + 1}", unit="img"):
            try:
                # Load image
                img = cv2.imread(str(img_path))
                if img is None:
                    logger.error("Failed to load image: %s", img_path)
                    db.log_operation('process_image', 'error',
                                     f'Failed to load: {img_path.name}')
                    continue

                img_h, img_w = img.shape[:2]
                filepath = str(img_path.resolve())

                # Add or get image record
                existing = db.get_image_by_path(filepath)
                if existing and existing['processing_status'] == 'completed':
                    if not args.force:
                        continue
                    # Force rescan: delete old faces for this image
                    cursor = db.conn.cursor()
                    cursor.execute("SELECT face_id FROM faces WHERE image_id = ?",
                                   (existing['image_id'],))
                    old_face_ids = [r['face_id'] for r in cursor.fetchall()]
                    if old_face_ids:
                        placeholders = ','.join('?' * len(old_face_ids))
                        cursor.execute(f"DELETE FROM cluster_faces WHERE face_id IN ({placeholders})",
                                       old_face_ids)
                        cursor.execute(f"DELETE FROM faces WHERE face_id IN ({placeholders})",
                                       old_face_ids)
                    cursor.execute("UPDATE images SET processing_status = 'pending', faces_detected = 0 WHERE image_id = ?",
                                   (existing['image_id'],))
                    db.conn.commit()
                if existing:
                    image_id = existing['image_id']
                else:
                    image_id = db.add_image(filepath, img_w, img_h)

                # Detect faces
                faces = face_app.get(img)
                total_faces_detected += len(faces)

                # Apply filtering
                stage_faces = filter_stage_faces(
                    faces,
                    y_min=args.y_min,
                    y_max=args.y_max,
                    x_min=args.x_min,
                    face_height_min=args.face_height_min,
                    apply_filter=filter_enabled
                )

                # Process each face
                for face in stage_faces:
                    bbox = face.bbox.astype(int)
                    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])

                    # Save face crop
                    crop_path = None
                    if args.save_crops:
                        crop_filename = f"{img_path.stem}_face_{total_faces_saved}.jpg"
                        crop_path = str(crops_dir / crop_filename)
                        save_face_crop(img, (x1, y1, x2, y2), crop_path)

                    # Store in database
                    db.add_face(
                        image_id=image_id,
                        bbox=(x1, y1, x2, y2),
                        embedding=face.normed_embedding,
                        confidence=float(face.det_score),
                        face_crop_path=crop_path
                    )
                    total_faces_saved += 1

                # Update image status
                db.update_image_status(image_id, 'completed', len(stage_faces))
                total_images_processed += 1

                tqdm.write(f"  {img_path.name}: {len(faces)} detected, "
                           f"{len(stage_faces)} stage faces")

            except Exception as e:
                logger.error("Error processing %s: %s", img_path.name, e)
                db.log_operation('process_image', 'error',
                                 f'Error: {img_path.name}: {e}')
                if existing or db.get_image_by_path(str(img_path.resolve())):
                    try:
                        db.update_image_status(image_id, 'error')
                    except Exception:
                        pass

        print(f"Batch {batch_idx + 1} complete: {len(batch)} images, "
              f"{total_faces_saved} stage faces so far")

    # Summary
    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)

    print("\n" + "=" * 42)
    print("Processing Complete")
    print("=" * 42)
    print(f"Total images processed: {total_images_processed}")
    print(f"Total faces detected: {total_faces_detected}")
    print(f"Stage faces saved: {total_faces_saved}")
    if total_images_processed > 0:
        print(f"Average stage faces per image: {total_faces_saved / total_images_processed:.1f}")
    print(f"Processing time: {minutes}m {seconds}s")

    db_size = Path(args.db).stat().st_size
    print(f"Database size: {db_size / 1024:.1f} KB")

    if args.save_crops:
        crop_count = len(list(crops_dir.glob('*.jpg')))
        print(f"Face crops saved: {crop_count} files")

    db.log_operation('process_image', 'success',
                     f'Processed {total_images_processed} images, '
                     f'{total_faces_saved} faces',
                     {'elapsed_seconds': elapsed})
    db.close()


def parse_args():
    parser = argparse.ArgumentParser(
        description='Face Detection Pipeline - Detect and extract faces from images'
    )
    parser.add_argument('--input-dir', required=True,
                        help='Directory containing images')
    parser.add_argument('--db', default='faces.db',
                        help='Database path (default: faces.db)')
    parser.add_argument('--batch-size', type=int, default=100,
                        help='Images per batch (default: 100)')
    parser.add_argument('--face-crops-dir', default='face_crops',
                        help='Where to save face crops (default: face_crops/)')
    parser.add_argument('--resume', action='store_true', default=True,
                        help='Skip already processed images (default: True)')
    parser.add_argument('--no-resume', dest='resume', action='store_false',
                        help='Reprocess all images')
    parser.add_argument('--force', action='store_true',
                        help='Force rescan: delete old faces and reprocess completed images')

    # Filtering parameters
    parser.add_argument('--y-min', type=int, default=700,
                        help='Minimum Y center position (default: 700)')
    parser.add_argument('--y-max', type=int, default=1050,
                        help='Maximum Y center position (default: 1050)')
    parser.add_argument('--x-min', type=int, default=1000,
                        help='Minimum X center position (default: 1000)')
    parser.add_argument('--face-height-min', type=int, default=140,
                        help='Minimum face height in pixels (default: 140)')
    parser.add_argument('--no-filter', action='store_true',
                        help='Disable position filtering (detect all faces)')
    parser.add_argument('--no-save-crops', dest='save_crops',
                        action='store_false',
                        help='Do not save face crop images')
    parser.add_argument('--recursive', action='store_true',
                        help='Scan subdirectories recursively')
    parser.set_defaults(save_crops=True)

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    process_images(args)
