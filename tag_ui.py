"""
Face Recognition Tagging System - Web UI

Flask-based interface for assigning names to face clusters.
Shows sample faces per cluster, tracks progress, supports keyboard shortcuts.
"""

import argparse
import io
import json
import logging
import os
import subprocess
import sys
import threading
import time
from flask import Flask, render_template, request, redirect, url_for, send_file, jsonify, Response
from database import FaceDatabase

logger = logging.getLogger(__name__)

app = Flask(__name__)

# Configured at startup
DB_PATH = 'faces.db'
SAMPLES_PER_CLUSTER = 5
EXPORT_DIR = 'exported_people'

# Pipeline state
pipeline_lock = threading.Lock()
pipeline_status = {
    'running': False,
    'step': '',
    'progress': 0,
    'messages': [],
    'complete': False,
    'error': False,
    'last_image_dir': '',
}


def get_db():
    """Get a database connection."""
    return FaceDatabase(DB_PATH)


@app.route('/')
def home():
    """Redirect to dashboard."""
    return redirect(url_for('dashboard'))


@app.route('/tag')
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

    # Get prev/next person IDs for navigation
    cursor.execute("""
        SELECT person_id FROM people
        WHERE total_appearances > 0
        ORDER BY total_appearances DESC, name
    """)
    all_people = [r['person_id'] for r in cursor.fetchall()]
    curr_idx = all_people.index(person_id) if person_id in all_people else -1
    prev_pid = all_people[curr_idx - 1] if curr_idx > 0 else None
    next_pid = all_people[curr_idx + 1] if curr_idx >= 0 and curr_idx < len(all_people) - 1 else None

    db.close()
    return render_template('person.html', person=person,
                           images=list(images.values()),
                           total_images=len(images),
                           prev_person_id=prev_pid,
                           next_person_id=next_pid)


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


@app.route('/delete_person', methods=['POST'])
def delete_person():
    """Delete a person and unlink all their faces."""
    person_id = request.form.get('person_id', type=int)
    if not person_id:
        return redirect(url_for('stats'))

    db = get_db()
    cursor = db.conn.cursor()

    cursor.execute("SELECT name FROM people WHERE person_id = ?", (person_id,))
    row = cursor.fetchone()
    name = row['name'] if row else '?'

    # Unlink faces from this person
    cursor.execute("UPDATE faces SET person_id = NULL WHERE person_id = ?", (person_id,))
    # Delete the person record
    cursor.execute("DELETE FROM people WHERE person_id = ?", (person_id,))
    db.conn.commit()
    db.log_operation('delete_person', 'success', f'Deleted person "{name}" (id={person_id})')
    db.close()

    return redirect(url_for('stats'))


@app.route('/export_all', methods=['POST'])
def export_all():
    """Trigger export of all tagged people to folders."""
    from search import export_all_to_folders
    db = get_db()
    export_all_to_folders(db, EXPORT_DIR)
    db.close()
    return redirect(url_for('stats'))


# --- Dashboard and Pipeline Routes ---

@app.route('/dashboard')
def dashboard():
    """Main dashboard with pipeline controls."""
    db = get_db()
    s = db.get_processing_stats()
    db.close()
    return render_template('dashboard.html', stats=s,
                           last_image_dir=pipeline_status.get('last_image_dir', ''))


@app.route('/run_pipeline', methods=['POST'])
def run_pipeline():
    """Start the processing pipeline in a background thread."""
    if pipeline_status['running']:
        return jsonify({'error': 'Pipeline already running'}), 409

    data = request.get_json()
    image_dir = data.get('image_dir', '').strip()
    recursive = data.get('recursive', True)

    if not image_dir:
        return jsonify({'error': 'No image directory specified'}), 400
    if not os.path.isdir(image_dir):
        return jsonify({'error': f'Directory not found: {image_dir}'}), 400

    pipeline_status['last_image_dir'] = image_dir

    settings = {
        'y_min': data.get('y_min', 700),
        'y_max': data.get('y_max', 1050),
        'x_min': data.get('x_min', 1000),
        'face_height_min': data.get('face_height_min', 140),
        'cluster_threshold': data.get('cluster_threshold', 0.6),
        'min_cluster_size': data.get('min_cluster_size', 2),
        'match_threshold': data.get('match_threshold', 0.55),
        'batch_size': data.get('batch_size', 100),
        'no_filter': data.get('no_filter', False),
    }

    thread = threading.Thread(
        target=_run_pipeline_thread,
        args=(image_dir, recursive, settings),
        daemon=True
    )
    thread.start()
    return jsonify({'status': 'started'})


@app.route('/pipeline_status')
def pipeline_status_sse():
    """SSE endpoint for streaming pipeline progress."""
    def generate():
        last_idx = 0
        while True:
            msgs = pipeline_status['messages']
            # Send new messages
            while last_idx < len(msgs):
                data = {
                    'step': pipeline_status['step'],
                    'progress': pipeline_status['progress'],
                    'message': msgs[last_idx],
                    'complete': pipeline_status['complete'],
                    'error': pipeline_status['error'],
                }
                yield f"data: {json.dumps(data)}\n\n"
                last_idx += 1

            if pipeline_status['complete'] or pipeline_status['error']:
                # Send final status
                data = {
                    'step': pipeline_status['step'],
                    'progress': pipeline_status['progress'],
                    'complete': pipeline_status['complete'],
                    'error': pipeline_status['error'],
                    'message': '',
                }
                yield f"data: {json.dumps(data)}\n\n"
                break

            time.sleep(0.5)

    return Response(generate(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


@app.route('/gpu_stats')
def gpu_stats():
    """Return current GPU utilization stats."""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode != 0:
            return jsonify({'error': 'nvidia-smi failed'})

        parts = result.stdout.strip().split(', ')
        return jsonify({
            'gpu_util': int(parts[0]),
            'mem_used': int(parts[1]),
            'mem_total': int(parts[2]),
            'temperature': int(parts[3]) if len(parts) > 3 else None,
        })
    except Exception as e:
        return jsonify({'error': str(e)})


@app.route('/db_stats')
def db_stats():
    """Return current database stats as JSON."""
    db = get_db()
    s = db.get_processing_stats()
    db.close()
    return jsonify(dict(s))


def _run_pipeline_thread(image_dir, recursive, settings=None):
    """Background thread that runs the full pipeline."""
    global pipeline_status
    if settings is None:
        settings = {}

    with pipeline_lock:
        pipeline_status['running'] = True
        pipeline_status['complete'] = False
        pipeline_status['error'] = False
        pipeline_status['messages'] = []
        pipeline_status['progress'] = 0
        pipeline_status['step'] = ''

    def log(msg):
        pipeline_status['messages'].append(msg)

    try:
        # Step 1: Process images
        pipeline_status['step'] = 'Processing Images'
        pipeline_status['progress'] = 0
        log(f'Starting image processing: {image_dir}')
        process_cmd = [
            sys.executable, 'process_images.py',
            '--input', image_dir, '--db', DB_PATH,
            '--batch-size', str(settings.get('batch_size', 100)),
            '--y-min', str(settings.get('y_min', 700)),
            '--y-max', str(settings.get('y_max', 1050)),
            '--x-min', str(settings.get('x_min', 1000)),
            '--face-height-min', str(settings.get('face_height_min', 140)),
        ]
        if recursive:
            process_cmd.append('--recursive')
        if settings.get('no_filter'):
            process_cmd.append('--no-filter')
        _run_step_subprocess(process_cmd, log, progress_range=(0, 60))

        # Step 2: Cluster faces
        pipeline_status['step'] = 'Clustering Faces'
        pipeline_status['progress'] = 60
        log('Starting face clustering...')
        _run_step_subprocess(
            [sys.executable, 'cluster_faces.py', '--db', DB_PATH,
             '--recalculate',
             '--threshold', str(settings.get('cluster_threshold', 0.6)),
             '--min-cluster-size', str(settings.get('min_cluster_size', 2))],
            log, progress_range=(60, 85)
        )

        # Step 3: Auto-tag
        pipeline_status['step'] = 'Auto-Tagging'
        pipeline_status['progress'] = 85
        log('Starting auto-tagging...')
        _run_step_subprocess(
            [sys.executable, 'auto_tag.py', '--db', DB_PATH,
             '--threshold', str(settings.get('match_threshold', 0.55))],
            log, progress_range=(85, 100)
        )

        pipeline_status['step'] = 'Complete'
        pipeline_status['progress'] = 100
        log('Pipeline complete!')
        pipeline_status['complete'] = True

    except Exception as e:
        pipeline_status['error'] = True
        log(f'ERROR: {str(e)}')
        logger.exception("Pipeline failed")

    finally:
        pipeline_status['running'] = False


def _run_step_subprocess(cmd, log_fn, progress_range=(0, 100)):
    """Run a pipeline step as subprocess, capturing output line by line."""
    start_pct, end_pct = progress_range

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    lines = []
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        # Filter out tqdm noise (partial progress bars)
        if '\r' in line:
            line = line.split('\r')[-1]
        if line.startswith('Batch ') and '%|' in line:
            continue  # skip tqdm progress bar fragments
        lines.append(line)
        log_fn(line)

        # Estimate progress within this step based on "Batch X/Y" pattern
        if 'Batch ' in line and 'complete' in line:
            try:
                # "Batch 5 complete: 100 images, 248 stage faces so far"
                # or "Processing batch 5/60"
                pass  # just let it accumulate
            except Exception:
                pass

        # Simple progress: interpolate based on line count
        if len(lines) > 0:
            # Clamp between start and end
            pct = min(start_pct + (end_pct - start_pct) * min(len(lines), 200) / 200,
                      end_pct - 1)
            pipeline_status['progress'] = int(pct)

    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f'Step failed with exit code {proc.returncode}')

    pipeline_status['progress'] = end_pct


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

    print(f"Face Tagging Dashboard")
    print(f"Database: {DB_PATH}")
    print(f"Dashboard: http://{args.host}:{args.port}/dashboard")

    app.run(host=args.host, port=args.port, debug=False)


if __name__ == '__main__':
    main()
