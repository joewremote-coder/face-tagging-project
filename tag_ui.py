"""
Face Recognition Tagging System - Web UI

Flask-based interface for assigning names to face clusters.
Shows sample faces per cluster, tracks progress, supports keyboard shortcuts.
"""

import argparse
import logging
import os
from flask import Flask, render_template, request, redirect, url_for, send_file, jsonify
from database import FaceDatabase

logger = logging.getLogger(__name__)

app = Flask(__name__)

# Configured at startup
DB_PATH = 'faces.db'
SAMPLES_PER_CLUSTER = 5
EXPORT_DIR = 'exported_people'


def get_db():
    """Get a database connection."""
    return FaceDatabase(DB_PATH)


@app.route('/')
def index():
    """Main tagging interface - show next untagged cluster."""
    db = get_db()
    cursor = db.conn.cursor()

    # Get progress stats
    cursor.execute("SELECT COUNT(*) FROM clusters")
    total_clusters = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM clusters WHERE is_tagged = 1")
    tagged_count = cursor.fetchone()[0]

    percent = int((tagged_count / total_clusters * 100)) if total_clusters > 0 else 0

    # Get next untagged cluster (largest first for more impactful tagging)
    cursor.execute("""
        SELECT cluster_id, representative_face_id, face_count
        FROM clusters
        WHERE is_tagged = 0
        ORDER BY face_count DESC
        LIMIT 1
    """)
    cluster = cursor.fetchone()

    if cluster is None:
        db.close()
        return render_template('index.html',
                               cluster=None,
                               tagged_count=tagged_count,
                               total_clusters=total_clusters,
                               percent=percent)

    cluster_id = cluster['cluster_id']
    face_count = cluster['face_count']

    # Get sample faces for this cluster
    cursor.execute("""
        SELECT f.face_id, f.face_crop_path, f.detection_confidence,
               f.image_id, i.filename
        FROM cluster_faces cf
        JOIN faces f ON cf.face_id = f.face_id
        JOIN images i ON f.image_id = i.image_id
        WHERE cf.cluster_id = ?
        ORDER BY cf.similarity_to_centroid DESC
        LIMIT ?
    """, (cluster_id, SAMPLES_PER_CLUSTER))
    sample_faces = cursor.fetchall()

    # Get unique image filenames for context
    cursor.execute("""
        SELECT DISTINCT i.filename
        FROM cluster_faces cf
        JOIN faces f ON cf.face_id = f.face_id
        JOIN images i ON f.image_id = i.image_id
        WHERE cf.cluster_id = ?
        LIMIT 10
    """, (cluster_id,))
    image_filenames = [row['filename'] for row in cursor.fetchall()]

    db.close()

    return render_template('index.html',
                           cluster={'cluster_id': cluster_id,
                                    'face_count': face_count},
                           sample_faces=sample_faces,
                           image_filenames=image_filenames,
                           tagged_count=tagged_count,
                           total_clusters=total_clusters,
                           percent=percent)


@app.route('/face_crop/<int:face_id>')
def face_crop(face_id):
    """Serve a face crop image."""
    db = get_db()
    cursor = db.conn.cursor()
    cursor.execute("SELECT face_crop_path FROM faces WHERE face_id = ?", (face_id,))
    row = cursor.fetchone()
    db.close()

    if row and row['face_crop_path'] and os.path.exists(row['face_crop_path']):
        return send_file(row['face_crop_path'], mimetype='image/jpeg')
    return "Not found", 404


@app.route('/tag_cluster', methods=['POST'])
def tag_cluster():
    """Assign a name to a cluster."""
    cluster_id = request.form.get('cluster_id', type=int)
    name = request.form.get('name', '').strip()

    if not cluster_id or not name:
        return redirect(url_for('index'))

    db = get_db()
    cursor = db.conn.cursor()

    # Create or get person record
    cursor.execute("SELECT person_id FROM people WHERE name = ?", (name,))
    person_row = cursor.fetchone()
    if person_row:
        person_id = person_row['person_id']
    else:
        cursor.execute(
            "INSERT INTO people (name, cluster_id) VALUES (?, ?)",
            (name, cluster_id)
        )
        person_id = cursor.lastrowid

    # Link all faces in cluster to this person
    cursor.execute("""
        UPDATE faces SET person_id = ?
        WHERE face_id IN (SELECT face_id FROM cluster_faces WHERE cluster_id = ?)
    """, (person_id, cluster_id))

    # Update person appearance count
    cursor.execute("""
        UPDATE people SET total_appearances = (
            SELECT COUNT(*) FROM faces WHERE person_id = ?
        ) WHERE person_id = ?
    """, (person_id, person_id))

    # Mark cluster as tagged
    cursor.execute("UPDATE clusters SET is_tagged = 1 WHERE cluster_id = ?",
                   (cluster_id,))

    db.conn.commit()
    db.log_operation('tag', 'success', f'Tagged cluster {cluster_id} as "{name}"')
    db.close()

    return redirect(url_for('index'))


@app.route('/skip_cluster', methods=['POST'])
def skip_cluster():
    """Skip to next untagged cluster by marking current as tagged (unnamed)."""
    cluster_id = request.form.get('cluster_id', type=int)
    if not cluster_id:
        return redirect(url_for('index'))

    db = get_db()
    cursor = db.conn.cursor()
    # Mark as tagged but with no person assigned -- effectively skipped
    cursor.execute("UPDATE clusters SET is_tagged = 1 WHERE cluster_id = ?",
                   (cluster_id,))
    db.conn.commit()
    db.log_operation('tag', 'success', f'Skipped cluster {cluster_id}')
    db.close()

    return redirect(url_for('index'))


@app.route('/not_a_person', methods=['POST'])
def not_a_person():
    """Mark cluster as false positive - remove cluster and face associations."""
    cluster_id = request.form.get('cluster_id', type=int)
    if not cluster_id:
        return redirect(url_for('index'))

    db = get_db()
    cursor = db.conn.cursor()

    # Remove cluster membership
    cursor.execute("DELETE FROM cluster_faces WHERE cluster_id = ?", (cluster_id,))
    # Remove cluster
    cursor.execute("DELETE FROM clusters WHERE cluster_id = ?", (cluster_id,))

    db.conn.commit()
    db.log_operation('tag', 'success', f'Marked cluster {cluster_id} as not a person')
    db.close()

    return redirect(url_for('index'))


@app.route('/stats')
def stats():
    """Show tagging progress statistics."""
    db = get_db()
    s = db.get_processing_stats()

    cursor = db.conn.cursor()
    cursor.execute("""
        SELECT p.person_id, p.name, p.total_appearances
        FROM people p
        ORDER BY p.total_appearances DESC
    """)
    people = cursor.fetchall()

    # Check if export directory exists
    export_exists = os.path.isdir(EXPORT_DIR)

    db.close()
    return render_template('stats.html', stats=s, people=people,
                           export_exists=export_exists, export_dir=EXPORT_DIR)


@app.route('/search', methods=['GET'])
def search():
    """Simple search interface."""
    query = request.args.get('q', '').strip()
    results = []

    if query:
        db = get_db()
        cursor = db.conn.cursor()
        cursor.execute("""
            SELECT p.name, p.total_appearances, i.filename, i.filepath,
                   f.face_id, f.detection_confidence
            FROM people p
            JOIN faces f ON f.person_id = p.person_id
            JOIN images i ON f.image_id = i.image_id
            WHERE p.name LIKE ?
            ORDER BY p.name, i.filename
        """, (f'%{query}%',))
        results = cursor.fetchall()
        db.close()

    return render_template('search.html', query=query, results=results)


@app.route('/person/<int:person_id>')
def person_detail(person_id):
    """Show all images for a tagged person."""
    db = get_db()
    cursor = db.conn.cursor()

    # Get person info
    cursor.execute("SELECT person_id, name, total_appearances FROM people WHERE person_id = ?",
                   (person_id,))
    person = cursor.fetchone()
    if person is None:
        db.close()
        return "Person not found", 404

    # Get all faces for this person with image info
    cursor.execute("""
        SELECT f.face_id, f.detection_confidence, f.face_crop_path,
               i.image_id, i.filename, i.filepath
        FROM faces f
        JOIN images i ON f.image_id = i.image_id
        WHERE f.person_id = ?
        ORDER BY i.filename
    """, (person_id,))
    faces = cursor.fetchall()

    # Group by unique images
    images = {}
    for face in faces:
        img_id = face['image_id']
        if img_id not in images:
            images[img_id] = {
                'image_id': img_id,
                'filename': face['filename'],
                'filepath': face['filepath'],
                'faces': []
            }
        images[img_id]['faces'].append(face)

    db.close()
    return render_template('person.html', person=person,
                           images=list(images.values()),
                           total_images=len(images))


@app.route('/original_image/<int:image_id>')
def original_image(image_id):
    """Serve an original full-size image."""
    db = get_db()
    cursor = db.conn.cursor()
    cursor.execute("SELECT filepath FROM images WHERE image_id = ?", (image_id,))
    row = cursor.fetchone()
    db.close()

    if row and row['filepath'] and os.path.exists(row['filepath']):
        return send_file(row['filepath'], mimetype='image/jpeg')
    return "Not found", 404


@app.route('/rename_person', methods=['POST'])
def rename_person():
    """Rename a person."""
    person_id = request.form.get('person_id', type=int)
    new_name = request.form.get('new_name', '').strip()

    if not person_id or not new_name:
        return redirect(url_for('stats'))

    db = get_db()
    cursor = db.conn.cursor()

    # Check for name collision
    cursor.execute("SELECT person_id FROM people WHERE name = ? AND person_id != ?",
                   (new_name, person_id))
    if cursor.fetchone():
        db.close()
        return f"Name '{new_name}' already exists", 400

    cursor.execute("SELECT name FROM people WHERE person_id = ?", (person_id,))
    old = cursor.fetchone()
    old_name = old['name'] if old else '?'

    cursor.execute("UPDATE people SET name = ? WHERE person_id = ?",
                   (new_name, person_id))
    db.conn.commit()
    db.log_operation('rename', 'success', f'Renamed "{old_name}" to "{new_name}"')
    db.close()

    return redirect(url_for('person_detail', person_id=person_id))


@app.route('/export_all', methods=['POST'])
def export_all():
    """Trigger export of all tagged people to folders."""
    from search import export_all_to_folders
    db = get_db()
    export_all_to_folders(db, EXPORT_DIR)
    db.close()
    return redirect(url_for('stats'))


def main():
    global DB_PATH, SAMPLES_PER_CLUSTER, EXPORT_DIR

    parser = argparse.ArgumentParser(
        description='Face Tagging Web UI'
    )
    parser.add_argument('--db', default='faces.db',
                        help='Database path (default: faces.db)')
    parser.add_argument('--port', type=int, default=5000,
                        help='Web server port (default: 5000)')
    parser.add_argument('--host', default='127.0.0.1',
                        help='Host address (default: 127.0.0.1)')
    parser.add_argument('--samples-per-cluster', type=int, default=5,
                        help='Number of sample faces to show (default: 5)')
    parser.add_argument('--export-dir', default='exported_people',
                        help='Export directory for person folders (default: exported_people/)')
    args = parser.parse_args()

    DB_PATH = args.db
    SAMPLES_PER_CLUSTER = args.samples_per_cluster
    EXPORT_DIR = args.export_dir

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('face_tagging.log'),
        ]
    )

    print(f"Face Tagging UI")
    print(f"Database: {DB_PATH}")
    print(f"Starting server at http://{args.host}:{args.port}")

    app.run(host=args.host, port=args.port, debug=False)


if __name__ == '__main__':
    main()
