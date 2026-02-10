"""
Face Recognition Tagging System - Auto Tagger

Automatically tags untagged clusters by:
1. Matching against known people using embedding similarity
2. Assigning random color_object names to unmatched clusters
"""

import argparse
import logging
import os
import random
import numpy as np

from database import FaceDatabase

logger = logging.getLogger(__name__)

COLORS = [
    'red', 'blue', 'green', 'gold', 'silver', 'orange', 'purple', 'pink',
    'bronze', 'amber', 'coral', 'teal', 'navy', 'lime', 'jade', 'ruby',
    'ivory', 'slate', 'copper', 'pearl', 'cobalt', 'scarlet', 'violet',
    'crimson', 'sage', 'indigo', 'maroon', 'olive', 'cyan', 'magenta',
]

OBJECTS = [
    'box', 'hammer', 'bottle', 'arrow', 'shield', 'feather', 'lantern',
    'anchor', 'bell', 'bridge', 'candle', 'crown', 'drum', 'falcon',
    'gate', 'harbor', 'jewel', 'knight', 'mirror', 'needle', 'orbit',
    'pillar', 'quill', 'river', 'stone', 'tower', 'vessel', 'wheel',
    'beacon', 'compass',
]


def generate_random_name(existing_names):
    """Generate a unique color_object name not in existing_names."""
    all_combos = [f"{c}_{o}" for c in COLORS for o in OBJECTS]
    random.shuffle(all_combos)
    for name in all_combos:
        if name not in existing_names:
            return name
    # Fallback: append a number
    for i in range(1, 10000):
        name = f"{random.choice(COLORS)}_{random.choice(OBJECTS)}_{i}"
        if name not in existing_names:
            return name
    raise RuntimeError("Could not generate unique name")


def compute_person_centroids(db):
    """Compute centroid embedding for each known person.

    Returns dict: {person_id: {'name': str, 'centroid': np.array}}
    """
    cursor = db.conn.cursor()
    cursor.execute("""
        SELECT p.person_id, p.name
        FROM people p
    """)
    people = cursor.fetchall()

    centroids = {}
    for person in people:
        pid = person['person_id']
        cursor.execute("SELECT embedding FROM faces WHERE person_id = ?", (pid,))
        rows = cursor.fetchall()
        if not rows:
            continue
        embeddings = np.array([db.load_embedding(r['embedding']) for r in rows])
        centroid = embeddings.mean(axis=0)
        centroid = centroid / np.linalg.norm(centroid)  # normalize
        centroids[pid] = {
            'name': person['name'],
            'centroid': centroid,
        }
    return centroids


def compute_cluster_centroid(db, cluster_id):
    """Compute the centroid embedding for a cluster."""
    cursor = db.conn.cursor()
    cursor.execute("""
        SELECT f.embedding
        FROM cluster_faces cf
        JOIN faces f ON cf.face_id = f.face_id
        WHERE cf.cluster_id = ?
    """, (cluster_id,))
    rows = cursor.fetchall()
    if not rows:
        return None
    embeddings = np.array([db.load_embedding(r['embedding']) for r in rows])
    centroid = embeddings.mean(axis=0)
    centroid = centroid / np.linalg.norm(centroid)
    return centroid


def find_best_match(cluster_centroid, person_centroids, threshold):
    """Find best matching person for a cluster centroid.

    Returns (person_id, similarity) or (None, 0.0)
    """
    best_pid = None
    best_sim = 0.0

    for pid, data in person_centroids.items():
        sim = float(np.dot(cluster_centroid, data['centroid']))
        if sim > best_sim:
            best_sim = sim
            best_pid = pid

    if best_sim >= threshold:
        return best_pid, best_sim
    return None, best_sim


def tag_cluster_as_person(db, cluster_id, person_id):
    """Link all faces in a cluster to a person and mark cluster tagged."""
    cursor = db.conn.cursor()

    # Link faces to person
    cursor.execute("""
        UPDATE faces SET person_id = ?
        WHERE face_id IN (SELECT face_id FROM cluster_faces WHERE cluster_id = ?)
    """, (person_id, cluster_id))

    # Update appearance count
    cursor.execute("""
        UPDATE people SET total_appearances = (
            SELECT COUNT(*) FROM faces WHERE person_id = ?
        ) WHERE person_id = ?
    """, (person_id, person_id))

    # Mark cluster tagged
    cursor.execute("UPDATE clusters SET is_tagged = 1 WHERE cluster_id = ?",
                   (cluster_id,))

    db.conn.commit()


def create_person_for_cluster(db, cluster_id, name):
    """Create a new person with given name, link cluster to them."""
    cursor = db.conn.cursor()

    cursor.execute("INSERT INTO people (name, cluster_id) VALUES (?, ?)",
                   (name, cluster_id))
    person_id = cursor.lastrowid

    tag_cluster_as_person(db, cluster_id, person_id)
    return person_id


def auto_tag(db, threshold=0.55, dry_run=False, reference_db_path=None):
    """Auto-tag all untagged clusters.

    Args:
        db: FaceDatabase instance
        threshold: Cosine similarity threshold for matching known people
        dry_run: If True, show what would happen without making changes
        reference_db_path: Optional path to another project's DB to import known people from
    """
    cursor = db.conn.cursor()

    # Get all untagged clusters
    cursor.execute("""
        SELECT cluster_id, face_count
        FROM clusters
        WHERE is_tagged = 0
        ORDER BY face_count DESC
    """)
    untagged = cursor.fetchall()

    if not untagged:
        print("No untagged clusters found.")
        return

    print(f"\nUntagged clusters: {len(untagged)}")

    # Compute known person centroids
    person_centroids = compute_person_centroids(db)
    print(f"Known people (this project): {len(person_centroids)}")

    # Import centroids from reference DB if provided
    ref_centroids = {}
    if reference_db_path and os.path.exists(reference_db_path):
        ref_db = FaceDatabase(reference_db_path)
        ref_centroids = compute_person_centroids(ref_db)
        ref_db.close()
        # Only import people not already known in this project
        known_names = {d['name'] for d in person_centroids.values()}
        imported = 0
        for ref_pid, ref_data in ref_centroids.items():
            if ref_data['name'] not in known_names:
                # Use negative IDs to distinguish reference people
                ref_key = -ref_pid
                person_centroids[ref_key] = ref_data
                imported += 1
        print(f"Imported from reference DB: {imported} people")
    print(f"Match threshold: {threshold}")
    print(f"Dry run: {dry_run}")
    print("-" * 60)

    # Collect existing names for random name generation
    cursor.execute("SELECT name FROM people")
    existing_names = {row['name'] for row in cursor.fetchall()}

    matched = 0
    new_names = 0

    for cluster in untagged:
        cid = cluster['cluster_id']
        fcount = cluster['face_count']

        centroid = compute_cluster_centroid(db, cid)
        if centroid is None:
            logger.warning("Cluster %d has no faces, skipping", cid)
            continue

        # Try to match against known people
        best_pid, best_sim = find_best_match(centroid, person_centroids, threshold)

        if best_pid is not None:
            pname = person_centroids[best_pid]['name']
            is_ref = best_pid < 0  # Matched a reference DB person
            label = "IMPORT" if is_ref else "MATCH"
            print(f"  Cluster {cid:>4d} ({fcount:>3d} faces) -> {label}: {pname} (sim={best_sim:.3f})")
            if not dry_run:
                if is_ref:
                    # Create person in current DB from reference match
                    new_pid = create_person_for_cluster(db, cid, pname)
                    existing_names.add(pname)
                    # Replace reference entry with real person_id
                    del person_centroids[best_pid]
                    person_centroids[new_pid] = {
                        'name': pname,
                        'centroid': compute_person_centroid_for_pid(db, new_pid),
                    }
                else:
                    tag_cluster_as_person(db, cid, best_pid)
                    person_centroids[best_pid]['centroid'] = compute_person_centroid_for_pid(db, best_pid)
            matched += 1
        else:
            rname = generate_random_name(existing_names)
            existing_names.add(rname)
            print(f"  Cluster {cid:>4d} ({fcount:>3d} faces) -> NEW: {rname} (best_sim={best_sim:.3f})")
            if not dry_run:
                new_pid = create_person_for_cluster(db, cid, rname)
                # Add new person to centroids for future matching
                person_centroids[new_pid] = {
                    'name': rname,
                    'centroid': centroid,
                }
            new_names += 1

    print("-" * 60)
    print(f"Matched to known people: {matched}")
    print(f"Assigned random names: {new_names}")
    print(f"Total auto-tagged: {matched + new_names}")

    if not dry_run:
        # Update appearance counts for all people
        cursor.execute("""
            UPDATE people SET total_appearances = (
                SELECT COUNT(*) FROM faces WHERE faces.person_id = people.person_id
            )
        """)
        # Remove people with no appearances (stale entries)
        cursor.execute("DELETE FROM people WHERE total_appearances = 0")
        db.conn.commit()

        db.log_operation('auto_tag', 'success',
                         f'Auto-tagged {matched + new_names} clusters '
                         f'({matched} matched, {new_names} new)',
                         {'threshold': threshold, 'matched': matched, 'new_names': new_names})


def compute_person_centroid_for_pid(db, person_id):
    """Recompute centroid for a person after merging new faces."""
    cursor = db.conn.cursor()
    cursor.execute("SELECT embedding FROM faces WHERE person_id = ?", (person_id,))
    rows = cursor.fetchall()
    if not rows:
        return None
    embeddings = np.array([db.load_embedding(r['embedding']) for r in rows])
    centroid = embeddings.mean(axis=0)
    centroid = centroid / np.linalg.norm(centroid)
    return centroid


def main():
    parser = argparse.ArgumentParser(
        description='Auto-tag untagged clusters by matching known people or assigning random names'
    )
    parser.add_argument('--db', default='faces.db',
                        help='Database path (default: faces.db)')
    parser.add_argument('--threshold', type=float, default=0.55,
                        help='Cosine similarity threshold for matching (default: 0.55)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show what would happen without making changes')
    parser.add_argument('--reference-db', default=None,
                        help='Path to another project DB to import known people from')
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('face_tagging.log'),
        ]
    )

    print("Auto-Tag Clusters")
    print("=" * 40)
    print(f"Database: {args.db}")
    if args.reference_db:
        print(f"Reference DB: {args.reference_db}")

    db = FaceDatabase(args.db)
    auto_tag(db, threshold=args.threshold, dry_run=args.dry_run,
             reference_db_path=args.reference_db)
    db.close()


if __name__ == '__main__':
    main()
