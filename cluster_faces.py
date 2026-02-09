"""
Face Recognition Tagging System - Clustering Pipeline

Groups similar faces together using cosine similarity and agglomerative clustering.
Each cluster represents a unique person across multiple photos.
"""

import argparse
import logging
import numpy as np
import time
from sklearn.cluster import AgglomerativeClustering
from tqdm import tqdm

from database import FaceDatabase

logger = logging.getLogger(__name__)


def compute_similarity_matrix(embeddings):
    """Compute pairwise cosine similarities.

    Args:
        embeddings: numpy array of shape (n_faces, 512)

    Returns:
        Similarity matrix of shape (n_faces, n_faces)
    """
    # Normalize embeddings
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / norms

    # Cosine similarity = dot product of normalized vectors
    return np.dot(normalized, normalized.T)


def cluster_faces(similarity_matrix, threshold=0.6, min_cluster_size=2):
    """Cluster faces using agglomerative clustering.

    Args:
        similarity_matrix: Pairwise similarity matrix
        threshold: Similarity threshold for same person (default 0.6)
        min_cluster_size: Minimum faces per cluster (default 2)

    Returns:
        cluster_labels: Array of cluster IDs for each face
    """
    # Convert similarity to distance
    distance_matrix = 1 - similarity_matrix
    # Clip small negative values from floating point
    np.clip(distance_matrix, 0, 2, out=distance_matrix)

    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=1 - threshold,
        metric='precomputed',
        linkage='average'
    )

    return clustering.fit_predict(distance_matrix)


def select_representative_face(face_ids, embeddings_dict):
    """Select the face closest to the cluster centroid.

    Args:
        face_ids: List of face_ids in this cluster
        embeddings_dict: Dict mapping face_id to embedding

    Returns:
        face_id of representative face, similarity scores
    """
    cluster_embeddings = np.array([embeddings_dict[fid] for fid in face_ids])
    centroid = np.mean(cluster_embeddings, axis=0)
    centroid = centroid / np.linalg.norm(centroid)

    similarities = []
    for emb in cluster_embeddings:
        norm_emb = emb / np.linalg.norm(emb)
        similarities.append(float(np.dot(centroid, norm_emb)))

    best_idx = np.argmax(similarities)
    return face_ids[best_idx], similarities


def run_clustering(args):
    """Main clustering pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('face_tagging.log'),
        ]
    )

    print("Face Clustering Pipeline")
    print("=" * 24)
    print(f"Database: {args.db}")

    db = FaceDatabase(args.db)

    # Check if clustering already exists
    stats = db.get_processing_stats()
    if stats['total_clusters'] > 0 and not args.recalculate:
        print(f"\nClustering already done ({stats['total_clusters']} clusters).")
        print("Use --recalculate to re-run.")
        db.close()
        return

    # Clear old clusters if recalculating
    if args.recalculate and stats['total_clusters'] > 0:
        print("Clearing existing clusters...")
        cursor = db.conn.cursor()
        cursor.execute("DELETE FROM cluster_faces")
        cursor.execute("UPDATE people SET cluster_id = NULL")
        cursor.execute("DELETE FROM clusters")
        # Preserve people table — auto_tag will re-link faces to people
        cursor.execute("UPDATE faces SET person_id = NULL")
        cursor.execute("UPDATE people SET total_appearances = 0")
        db.conn.commit()

    # Load embeddings
    print("\nLoading face embeddings...")
    faces = db.get_all_faces()
    if len(faces) < 2:
        print(f"Only {len(faces)} face(s) in database. Need at least 2 to cluster.")
        db.close()
        return

    face_ids = []
    embeddings_dict = {}
    embeddings_list = []

    for face in faces:
        fid = face['face_id']
        emb = db.load_embedding(face['embedding'])
        face_ids.append(fid)
        embeddings_dict[fid] = emb
        embeddings_list.append(emb)

    embeddings = np.array(embeddings_list)
    print(f"  Loaded {len(face_ids)} faces")

    # Compute similarity matrix
    print("\nComputing similarity matrix...")
    start = time.time()
    sim_matrix = compute_similarity_matrix(embeddings)
    elapsed = time.time() - start
    print(f"  Computed {len(face_ids)**2:,} pairwise similarities ({elapsed:.1f}s)")

    # Run clustering
    print(f"\nRunning agglomerative clustering (threshold={args.threshold})...")
    start = time.time()
    labels = cluster_faces(sim_matrix, threshold=args.threshold,
                           min_cluster_size=args.min_cluster_size)
    elapsed = time.time() - start

    unique_labels = set(labels)
    num_clusters = len(unique_labels)
    print(f"  Found {num_clusters} clusters ({elapsed:.1f}s)")

    # Build cluster -> face_ids mapping
    cluster_map = {}
    for i, label in enumerate(labels):
        cluster_map.setdefault(int(label), []).append(face_ids[i])

    # Filter out clusters below min size
    filtered_map = {}
    singleton_count = 0
    for label, fids in cluster_map.items():
        if len(fids) >= args.min_cluster_size:
            filtered_map[label] = fids
        else:
            singleton_count += len(fids)

    # Store clusters in database
    print("\nSelecting representative faces and saving to database...")
    cursor = db.conn.cursor()

    for label, fids in tqdm(filtered_map.items(), desc="Clusters", unit="cluster"):
        # Select representative face
        rep_face_id, similarities = select_representative_face(fids, embeddings_dict)

        # Create cluster record
        cursor.execute(
            """INSERT INTO clusters (representative_face_id, face_count)
               VALUES (?, ?)""",
            (rep_face_id, len(fids))
        )
        cluster_id = cursor.lastrowid

        # Add cluster membership
        for i, fid in enumerate(fids):
            cursor.execute(
                """INSERT INTO cluster_faces (cluster_id, face_id, similarity_to_centroid)
                   VALUES (?, ?, ?)""",
                (cluster_id, fid, similarities[i])
            )

    db.conn.commit()

    # Print statistics
    cluster_sizes = [len(fids) for fids in filtered_map.values()]
    if cluster_sizes:
        print(f"\nCluster size distribution:")
        ranges = [(1, 5), (6, 10), (11, 50), (51, 100), (101, float('inf'))]
        range_labels = ['1-5', '6-10', '11-50', '51-100', '100+']
        for (lo, hi), rlabel in zip(ranges, range_labels):
            count = sum(1 for s in cluster_sizes if lo <= s <= hi)
            if count > 0:
                print(f"  {rlabel} faces: {count} clusters")

        print(f"\nLargest cluster: {max(cluster_sizes)} faces")

    final_stats = db.get_processing_stats()
    print(f"\n{'=' * 24}")
    print("Clustering Complete")
    print(f"{'=' * 24}")
    print(f"Total faces: {len(face_ids)}")
    print(f"Clusters created: {final_stats['total_clusters']}")
    if singleton_count > 0 and args.min_cluster_size > 1:
        print(f"Unclustered faces (below min size {args.min_cluster_size}): {singleton_count}")
    if cluster_sizes:
        print(f"Average cluster size: {np.mean(cluster_sizes):.1f}")

    db.log_operation('cluster', 'success',
                     f'Created {final_stats["total_clusters"]} clusters from {len(face_ids)} faces',
                     {'threshold': args.threshold, 'algorithm': 'agglomerative'})
    db.close()


def parse_args():
    parser = argparse.ArgumentParser(
        description='Face Clustering Pipeline - Group similar faces together'
    )
    parser.add_argument('--db', default='faces.db',
                        help='Database path (default: faces.db)')
    parser.add_argument('--threshold', type=float, default=0.6,
                        help='Similarity threshold for same person (default: 0.6)')
    parser.add_argument('--min-cluster-size', type=int, default=2,
                        help='Minimum faces per cluster (default: 2)')
    parser.add_argument('--recalculate', action='store_true',
                        help='Re-run clustering even if already done')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    run_clustering(args)
