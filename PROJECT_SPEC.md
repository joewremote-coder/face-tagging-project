# Face Recognition Tagging System - Project Specification

## Project Overview

Build a face recognition and tagging system to process 3000-4000 group photos from stage events. The system will:
1. Detect and extract faces from stage areas only (filtering out audience/background)
2. Cluster similar faces automatically (same person across multiple photos)
3. Provide a web UI for tagging clusters with names
4. Enable searching for all photos containing a specific person

## Technical Stack

- **Language**: Python 3.12
- **Face Detection**: InsightFace (already installed in venv)
- **Database**: SQLite3
- **Web UI**: Flask (simple, lightweight)
- **Clustering**: scikit-learn (HDBSCAN or Agglomerative)
- **Image Processing**: OpenCV (already installed)

## Project Structure

```
face_tagging/
├── insightface_env/          # Existing virtual environment
├── database.py               # Database setup and helper functions
├── process_images.py         # Bulk image processing (Phase 1)
├── cluster_faces.py          # Face clustering (Phase 2)
├── tag_ui.py                 # Web UI for tagging (Phase 3)
├── search.py                 # Search and retrieval (Phase 3)
├── requirements.txt          # Python dependencies
├── README.md                 # Usage documentation
├── faces.db                  # SQLite database (created at runtime)
└── face_crops/              # Directory for extracted face images (created at runtime)
```

## Phase 1: Database + Bulk Processing

### Database Schema (database.py)

```sql
-- Images table
CREATE TABLE IF NOT EXISTS images (
    image_id INTEGER PRIMARY KEY AUTOINCREMENT,
    filepath TEXT UNIQUE NOT NULL,
    filename TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    date_taken TIMESTAMP,
    date_processed TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    total_faces INTEGER DEFAULT 0,
    processing_status TEXT DEFAULT 'pending'  -- pending, completed, error
);

-- Faces table
CREATE TABLE IF NOT EXISTS faces (
    face_id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER NOT NULL,
    person_id INTEGER,  -- NULL until tagged
    bbox_x1 INTEGER NOT NULL,
    bbox_y1 INTEGER NOT NULL,
    bbox_x2 INTEGER NOT NULL,
    bbox_y2 INTEGER NOT NULL,
    center_x INTEGER NOT NULL,
    center_y INTEGER NOT NULL,
    face_width INTEGER NOT NULL,
    face_height INTEGER NOT NULL,
    embedding BLOB NOT NULL,  -- 512 floats as binary
    detection_confidence REAL NOT NULL,
    face_crop_path TEXT,
    FOREIGN KEY(image_id) REFERENCES images(image_id),
    FOREIGN KEY(person_id) REFERENCES people(person_id)
);

-- People table
CREATE TABLE IF NOT EXISTS people (
    person_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE,
    cluster_id INTEGER,
    total_appearances INTEGER DEFAULT 0,
    date_created TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(cluster_id) REFERENCES clusters(cluster_id)
);

-- Clusters table
CREATE TABLE IF NOT EXISTS clusters (
    cluster_id INTEGER PRIMARY KEY AUTOINCREMENT,
    representative_face_id INTEGER,
    face_count INTEGER DEFAULT 0,
    is_tagged BOOLEAN DEFAULT 0,
    created_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(representative_face_id) REFERENCES faces(face_id)
);

-- Cluster membership table (many-to-many relationship)
CREATE TABLE IF NOT EXISTS cluster_faces (
    cluster_id INTEGER NOT NULL,
    face_id INTEGER NOT NULL,
    similarity_to_centroid REAL,
    PRIMARY KEY(cluster_id, face_id),
    FOREIGN KEY(cluster_id) REFERENCES clusters(cluster_id),
    FOREIGN KEY(face_id) REFERENCES faces(face_id)
);

-- Processing log table
CREATE TABLE IF NOT EXISTS processing_log (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    operation TEXT NOT NULL,  -- 'process_image', 'cluster', 'tag', 'search'
    status TEXT NOT NULL,     -- 'success', 'error', 'warning'
    message TEXT,
    details TEXT  -- JSON string for additional data
);

-- Indexes for performance
CREATE INDEX IF NOT EXISTS idx_faces_person_id ON faces(person_id);
CREATE INDEX IF NOT EXISTS idx_faces_image_id ON faces(image_id);
CREATE INDEX IF NOT EXISTS idx_cluster_faces_cluster ON cluster_faces(cluster_id);
CREATE INDEX IF NOT EXISTS idx_cluster_faces_face ON cluster_faces(face_id);
CREATE INDEX IF NOT EXISTS idx_images_status ON images(processing_status);
```

### database.py Functions

```python
class FaceDatabase:
    def __init__(self, db_path='faces.db'):
        """Initialize database connection and create tables"""
        
    def init_database(self):
        """Create all tables and indexes"""
        
    def add_image(self, filepath, width, height, date_taken=None):
        """Add image record, return image_id"""
        
    def add_face(self, image_id, bbox, embedding, confidence, face_crop_path=None):
        """Add face record with embedding, return face_id"""
        
    def get_image_by_path(self, filepath):
        """Get image record by filepath"""
        
    def get_faces_by_image(self, image_id):
        """Get all faces for an image"""
        
    def get_all_faces(self):
        """Get all face records with embeddings"""
        
    def update_image_status(self, image_id, status, total_faces=None):
        """Update processing status"""
        
    def save_embedding(self, embedding):
        """Convert numpy array to binary blob for storage"""
        
    def load_embedding(self, blob):
        """Convert binary blob back to numpy array"""
        
    def log_operation(self, operation, status, message, details=None):
        """Log processing operations"""
        
    def get_unprocessed_images(self):
        """Get images with status='pending'"""
        
    def get_processing_stats(self):
        """Get summary statistics (total images, faces, clusters, etc.)"""
```

### process_images.py

**Purpose**: Bulk process images, detect faces, extract embeddings, store in database.

**Key Requirements**:
- Process images in batches (default 100 per batch)
- Use proven filtering logic: Y-center 700-1050, X-center >1000, height >140px
- Support resume capability (skip already processed images)
- Save face crops for UI display
- Show progress bar with ETA
- Handle errors gracefully (log and continue)

**Command Line Interface**:
```bash
python process_images.py --input-dir /path/to/images [OPTIONS]

Options:
  --input-dir PATH          Directory containing images (required)
  --db PATH                 Database path (default: faces.db)
  --batch-size INT          Images per batch (default: 100)
  --face-crops-dir PATH     Where to save face crops (default: face_crops/)
  --resume                  Skip already processed images (default: True)
  --y-min INT               Minimum Y center position (default: 700)
  --y-max INT               Maximum Y center position (default: 1050)
  --x-min INT               Minimum X center position (default: 1000)
  --face-height-min INT     Minimum face height in pixels (default: 140)
  --no-filter               Disable position filtering (detect all faces)
  --save-crops              Save individual face crop images (default: True)
  
Note: Default filter values work for stage shots. For closeups or different 
framing, adjust Y/X parameters. Use --no-filter to disable filtering entirely.
```

**Processing Flow**:
```
1. Initialize database connection
2. Scan input directory for image files (.jpg, .jpeg, .png)
3. Filter out already processed images (if --resume)
4. Initialize InsightFace
5. For each batch:
   a. Load images
   b. Detect all faces
   c. Apply position/size filters (stage only)
   d. Extract embeddings
   e. Save face crops
   f. Store in database
   g. Update progress bar
6. Print summary statistics
```

**Output**:
```
Processing Images: Face Detection Pipeline
==========================================
Database: faces.db
Input directory: /path/to/photos
Found 4000 images (3847 unprocessed)

Initializing InsightFace...
✓ Loaded models

Processing batch 1/39 (100 images)
  ├─ DSC_7733.jpg: 5 faces detected, 5 stage faces
  ├─ DSC_7734.jpg: 8 faces detected, 4 stage faces
  ├─ DSC_7735.jpg: 12 faces detected, 6 stage faces
  └─ ...
Progress: [████████░░░░░░░░░░] 20% (ETA: 45 minutes)

Batch 1 complete: 100 images, 487 stage faces
...

==========================================
Processing Complete
==========================================
Total images processed: 3847
Total faces detected: 18,432
Average faces per image: 4.8
Processing time: 2h 15m
Database size: 487 MB
Face crops saved: 18,432 files (2.1 GB)
```

**Error Handling**:
- Corrupted images: Log error, skip, continue
- Face detection failures: Log warning, store image with 0 faces
- Database errors: Log error, attempt rollback, exit gracefully

### Face Filtering Logic (from existing extract_table_faces.py)

```python
def filter_stage_faces(faces, img_shape, y_min=700, y_max=1050, x_min=1000, 
                       face_height_min=140, apply_filter=True):
    """
    Filter to keep only faces matching position/size criteria.
    Designed for stage shots but configurable for other scenarios.
    
    Args:
        faces: List of face objects from InsightFace
        img_shape: Tuple of (height, width, channels)
        y_min: Minimum Y center position (default: 700 for stage)
        y_max: Maximum Y center position (default: 1050 for stage)
        x_min: Minimum X center position (default: 1000 to exclude far left)
        face_height_min: Minimum face height in pixels (default: 140)
        apply_filter: If False, return all faces (default: True)
    
    Returns:
        List of filtered face objects
    """
    if not apply_filter:
        return faces
    
    filtered_faces = []
    
    for face in faces:
        bbox = face.bbox.astype(int)
        center_y = (bbox[1] + bbox[3]) // 2
        center_x = (bbox[0] + bbox[2]) // 2
        height = bbox[3] - bbox[1]
        
        # Apply filtering criteria
        if (y_min < center_y < y_max and      # Y-position range
            height > face_height_min and      # Minimum face size
            center_x > x_min):                # X-position threshold
            filtered_faces.append(face)
    
    return filtered_faces

# Usage in process_images.py:
# stage_faces = filter_stage_faces(faces, img.shape, 
#                                   y_min=args.y_min, 
#                                   y_max=args.y_max,
#                                   x_min=args.x_min,
#                                   face_height_min=args.face_height_min,
#                                   apply_filter=not args.no_filter)
```

## Phase 2: Clustering

### cluster_faces.py

**Purpose**: Group similar faces together (same person across multiple images).

**Key Requirements**:
- Load all embeddings from database
- Compute pairwise similarities (cosine similarity)
- Cluster using HDBSCAN or Agglomerative Clustering
- Store cluster assignments in database
- Select representative face for each cluster (closest to centroid)

**Command Line Interface**:
```bash
python cluster_faces.py [OPTIONS]

Options:
  --db PATH                 Database path (default: faces.db)
  --threshold FLOAT         Similarity threshold for same person (default: 0.6)
  --min-cluster-size INT    Minimum faces per cluster (default: 2)
  --algorithm TEXT          Clustering algorithm: hdbscan|agglomerative (default: agglomerative)
  --recalculate             Re-run clustering even if already done
```

**Clustering Approach**:

**Option 1: Agglomerative Clustering (Recommended)**
- Convert similarity to distance: `distance = 1 - similarity`
- Use average linkage
- Cut dendrogram at threshold distance
- Pros: Deterministic, handles varying cluster sizes
- Cons: O(n²) memory for distance matrix

**Option 2: HDBSCAN**
- Density-based clustering
- Auto-determines number of clusters
- Pros: No need to specify threshold precisely
- Cons: More complex, may create too many small clusters

**Implementation Notes**:
```python
def compute_similarity_matrix(embeddings):
    """
    Compute pairwise cosine similarities
    
    Args:
        embeddings: numpy array of shape (n_faces, 512)
    
    Returns:
        Similarity matrix of shape (n_faces, n_faces)
    """
    # Normalize embeddings
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    
    # Compute cosine similarity (dot product of normalized vectors)
    similarity_matrix = np.dot(embeddings, embeddings.T)
    
    return similarity_matrix

def cluster_faces(similarity_matrix, threshold=0.6):
    """
    Cluster faces using agglomerative clustering
    
    Args:
        similarity_matrix: Pairwise similarity matrix
        threshold: Similarity threshold for same person
    
    Returns:
        cluster_labels: Array of cluster IDs for each face
    """
    from sklearn.cluster import AgglomerativeClustering
    
    # Convert similarity to distance
    distance_matrix = 1 - similarity_matrix
    
    # Cluster
    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=1-threshold,
        affinity='precomputed',
        linkage='average'
    )
    
    cluster_labels = clustering.fit_predict(distance_matrix)
    
    return cluster_labels

def select_representative_face(cluster_face_ids, embeddings):
    """
    Select the face closest to cluster centroid
    
    Args:
        cluster_face_ids: List of face_ids in this cluster
        embeddings: Dict mapping face_id to embedding
    
    Returns:
        face_id of representative face
    """
    cluster_embeddings = np.array([embeddings[fid] for fid in cluster_face_ids])
    centroid = np.mean(cluster_embeddings, axis=0)
    centroid = centroid / np.linalg.norm(centroid)
    
    # Find closest face to centroid
    similarities = [np.dot(centroid, emb / np.linalg.norm(emb)) 
                   for emb in cluster_embeddings]
    
    best_idx = np.argmax(similarities)
    return cluster_face_ids[best_idx]
```

**Processing Flow**:
```
1. Load all face embeddings from database
2. Compute similarity matrix (n×n)
3. Run clustering algorithm
4. For each cluster:
   a. Select representative face
   b. Create cluster record in DB
   c. Link all faces to cluster
5. Print clustering statistics
```

**Output**:
```
Face Clustering Pipeline
========================
Database: faces.db
Loading face embeddings...
✓ Loaded 18,432 faces

Computing similarity matrix...
Progress: [████████████████████] 100%
✓ Computed 169,745,856 pairwise similarities

Running agglomerative clustering (threshold=0.6)...
✓ Found 143 clusters

Cluster size distribution:
  1-5 faces: 23 clusters
  6-10 faces: 31 clusters
  11-50 faces: 67 clusters
  51-100 faces: 18 clusters
  100+ faces: 4 clusters

Largest cluster: 247 faces (likely recurring host/performer)

Selecting representative faces...
✓ Selected representatives for all clusters

Saving to database...
✓ Updated cluster assignments

========================
Clustering Complete
========================
Total faces: 18,432
Unique people (clusters): 143
Average appearances per person: 128.9
Singleton faces (1 appearance): 856
```

## Phase 3: Tagging UI + Search

### tag_ui.py

**Purpose**: Simple web interface for assigning names to face clusters.

**Key Requirements**:
- Flask-based web server (localhost only)
- Show untagged clusters one at a time
- Display 5 representative faces per cluster
- Input field for name
- Buttons: "Tag Cluster", "Skip", "Not a Person"
- Track progress (X of Y clusters tagged)
- Keyboard shortcuts (Enter=tag, S=skip, N=not a person)

**Command Line Interface**:
```bash
python tag_ui.py [OPTIONS]

Options:
  --db PATH                 Database path (default: faces.db)
  --port INT                Web server port (default: 5000)
  --host TEXT               Host address (default: 127.0.0.1)
  --samples-per-cluster INT Number of sample faces to show (default: 5)
```

**Web UI Routes**:
```python
@app.route('/')
def index():
    """Main tagging interface"""
    # Show current cluster with sample faces
    # Display progress bar
    # Input form for name

@app.route('/tag_cluster', methods=['POST'])
def tag_cluster():
    """Assign name to cluster"""
    # Get cluster_id and name from form
    # Create person record
    # Link all faces in cluster to person
    # Return next cluster

@app.route('/skip_cluster', methods=['POST'])
def skip_cluster():
    """Skip to next untagged cluster"""

@app.route('/not_a_person', methods=['POST'])
def not_a_person():
    """Mark cluster as false positive"""
    # Delete cluster and all face associations

@app.route('/stats')
def stats():
    """Show tagging progress statistics"""

@app.route('/search', methods=['GET'])
def search():
    """Search for tagged people"""
    # Simple search interface (bonus feature)
```

**HTML Template (simple, functional)**:
```html
<!DOCTYPE html>
<html>
<head>
    <title>Face Tagging</title>
    <style>
        body { font-family: Arial; max-width: 1200px; margin: 0 auto; padding: 20px; }
        .progress { background: #e0e0e0; height: 30px; border-radius: 5px; margin: 20px 0; }
        .progress-bar { background: #4CAF50; height: 100%; border-radius: 5px; }
        .cluster { border: 2px solid #ddd; padding: 20px; margin: 20px 0; }
        .faces { display: flex; gap: 10px; margin: 20px 0; }
        .face-img { width: 150px; height: 150px; object-fit: cover; border: 1px solid #ccc; }
        .controls { margin: 20px 0; }
        input[type="text"] { padding: 10px; width: 300px; font-size: 16px; }
        button { padding: 10px 20px; font-size: 16px; margin: 5px; cursor: pointer; }
        .tag-btn { background: #4CAF50; color: white; }
        .skip-btn { background: #ff9800; color: white; }
        .delete-btn { background: #f44336; color: white; }
    </style>
</head>
<body>
    <h1>Face Tagging Interface</h1>
    <p>Progress: {{ tagged_count }}/{{ total_clusters }} clusters tagged ({{ percent }}%)</p>
    <div class="progress">
        <div class="progress-bar" style="width: {{ percent }}%"></div>
    </div>
    
    {% if cluster %}
    <div class="cluster">
        <h2>Cluster #{{ cluster.cluster_id }} ({{ cluster.face_count }} appearances)</h2>
        <div class="faces">
            {% for face in sample_faces %}
            <img src="{{ url_for('static', filename=face.crop_path) }}" class="face-img">
            {% endfor %}
        </div>
        
        <div class="controls">
            <form method="POST" action="/tag_cluster" id="tag-form">
                <input type="hidden" name="cluster_id" value="{{ cluster.cluster_id }}">
                <label>Name: <input type="text" name="name" id="name-input" autofocus></label>
                <button type="submit" class="tag-btn">Tag Cluster (Enter)</button>
            </form>
            
            <form method="POST" action="/skip_cluster" style="display:inline">
                <input type="hidden" name="cluster_id" value="{{ cluster.cluster_id }}">
                <button type="submit" class="skip-btn">Skip (S)</button>
            </form>
            
            <form method="POST" action="/not_a_person" style="display:inline">
                <input type="hidden" name="cluster_id" value="{{ cluster.cluster_id }}">
                <button type="submit" class="delete-btn">Not a Person (N)</button>
            </form>
        </div>
        
        <p><small>Images: {{ image_filenames|join(', ') }}</small></p>
    </div>
    {% else %}
    <h2>All clusters tagged! 🎉</h2>
    <p><a href="/stats">View statistics</a></p>
    {% endif %}
    
    <script>
        // Keyboard shortcuts
        document.addEventListener('keydown', function(e) {
            if (e.key === 's' && !e.target.matches('input')) {
                document.querySelector('.skip-btn').click();
            }
            if (e.key === 'n' && !e.target.matches('input')) {
                if (confirm('Mark this cluster as not a person?')) {
                    document.querySelector('.delete-btn').click();
                }
            }
        });
    </script>
</body>
</html>
```

### search.py

**Purpose**: Search for all images containing a specific person.

**Command Line Interface**:
```bash
python search.py --name "John Doe" [OPTIONS]

Options:
  --db PATH                 Database path (default: faces.db)
  --name TEXT               Person name to search for (required)
  --output-csv PATH         Save results to CSV (default: search_results.csv)
  --annotate                Create annotated copies of images with faces highlighted
  --output-dir PATH         Directory for annotated images (default: search_results/)
  --show-stats              Show detailed statistics
  --list-people             List all tagged people (ignores --name)
```

**Output Format (CSV)**:
```csv
image_path,person_name,bbox_x1,bbox_y1,bbox_x2,bbox_y2,detection_confidence,image_date
/path/to/DSC_7733.jpg,John Doe,1928,900,2071,1069,0.874,2024-03-15
/path/to/DSC_7755.jpg,John Doe,2103,845,2246,1014,0.891,2024-03-15
...
```

**Example Output**:
```
Face Search: John Doe
=====================
Database: faces.db

Searching for: John Doe
✓ Found person_id: 47

Results:
  Total appearances: 23 images
  Date range: 2024-03-15 to 2024-05-22
  Average confidence: 0.867

Saving results to: search_results.csv
✓ Saved 23 rows

Annotations: --annotate flag not set
To create highlighted images, run:
  python search.py --name "John Doe" --annotate --output-dir ./results
```

**Annotated Images** (if --annotate):
- Copy original images to output directory
- Draw green bounding boxes around matched faces
- Add label with person name
- Prefix filename with person name: `John_Doe_DSC_7733.jpg`

## Requirements.txt

```
# Core dependencies (already installed in venv)
insightface>=0.7.3
onnxruntime-gpu>=1.16.0
opencv-python>=4.8.0
numpy>=1.24.0

# New dependencies for this project
Flask>=3.0.0
scikit-learn>=1.3.0
hdbscan>=0.8.33
tqdm>=4.66.0
Pillow>=10.0.0
```

## Testing Strategy

**Phase 1 Testing**:
1. Process 10 test images
2. Verify face crops are saved correctly
3. Check database contains correct number of faces
4. Verify embeddings are stored as binary blobs
5. Test resume functionality (run twice, should skip processed images)

**Phase 2 Testing**:
1. Run clustering on test dataset
2. Manually verify a few clusters look correct (same person)
3. Check cluster size distribution makes sense
4. Verify representative faces are selected

**Phase 3 Testing**:
1. Start tag UI, verify it loads
2. Tag a few clusters with test names
3. Search for tagged person
4. Verify CSV output is correct
5. Test annotated image generation

## Error Handling & Logging

All scripts should:
- Log to both console and file (`face_tagging.log`)
- Use Python `logging` module with levels: DEBUG, INFO, WARNING, ERROR
- Gracefully handle common errors:
  - Missing files
  - Corrupted images
  - Database locks
  - Out of memory (batch processing)
  - Network issues (if downloading models)

## Performance Optimization

**For 4000 images**:
- Batch processing: 100 images at a time
- Checkpoint after each batch (can resume)
- Use multiprocessing for image loading (optional)
- Cache similarity matrix on disk (clustering)
- Use prepared SQL statements (faster inserts)
- Consider using FAISS for nearest neighbor search if >50k faces

## Success Criteria

**Phase 1 Complete When**:
- Can process 4000 images without errors
- All face crops saved correctly
- Database populated with all faces and embeddings
- Can resume interrupted processing

**Phase 2 Complete When**:
- Clustering runs successfully on full dataset
- Cluster quality is reasonable (manual spot check)
- Representative faces selected for all clusters

**Phase 3 Complete When**:
- Web UI loads and displays clusters
- Can tag clusters with names
- Search returns correct results
- Annotated images generated correctly

## Future Enhancements (Optional)

- Export tagged database to JSON/CSV for backup
- Import existing name mappings
- Merge/split clusters manually
- Face quality scoring (blur detection)
- Duplicate image detection
- Batch export: all photos of person X to folder
- Timeline view: show person appearances chronologically
- Multi-person search: photos with both X and Y

## Notes for Claude Code

**Start with**:
1. Create `database.py` with all schema and helper functions
2. Create `process_images.py` with face detection pipeline
3. Test on 5-10 sample images before proceeding

**Then**:
4. Create `cluster_faces.py` with agglomerative clustering
5. Test clustering on processed faces

**Finally**:
6. Create `tag_ui.py` with Flask web interface
7. Create `search.py` with search functionality
8. Create comprehensive README.md

**Key Files to Reference**:
- `extract_table_faces.py` - Has proven filtering logic
- `face_metadata.json` - Example data structure
- `DSC_7733.jpg` - Sample image for testing

**Testing Checkpoints**:
- After database.py: Run init, verify tables created
- After process_images.py: Process 5 images, verify DB populated
- After cluster_faces.py: Cluster test data, verify results
- After tag_ui.py: Launch UI, tag a cluster
- After search.py: Search for tagged person

Let me know if you need any clarification on requirements!
