# Face Recognition Tagging System - Setup Guide

## Quick Start for Claude Code

This project builds a face recognition and tagging system in 3 phases. Follow this guide to build and test each phase before proceeding to the next.

## Prerequisites

- Python 3.12
- Virtual environment set up at: `~/Documents/HDD/joeworm/face_tagging_project/insightface_env`
- InsightFace and OpenCV installed in venv
- Working directory: `~/Documents/HDD/joeworm/face_tagging_project/`

## Existing Files to Reference

- `extract_table_faces.py` - Contains proven face filtering logic
- `face_metadata.json` - Example data structure for face metadata
- `DSC_7733.jpg` - Sample test image (2000x1600, ~15 faces)

## Phase 1: Database + Processing

### Goals
1. Create SQLite database with proper schema
2. Build bulk image processor
3. Test on 5-10 sample images

### Files to Create
- `database.py` - Database initialization and helper functions
- `process_images.py` - Bulk image processing with face detection
- `requirements.txt` - Python dependencies

### Build Order
1. **First**: Create `database.py`
   - Implement all tables from PROJECT_SPEC.md
   - Add helper functions for CRUD operations
   - Test: Run `python -c "from database import FaceDatabase; db = FaceDatabase(); db.init_database()"` to verify tables created

2. **Second**: Create `process_images.py`
   - Use existing venv: `insightface_env`
   - Copy filtering logic from `extract_table_faces.py`:
     - Y-center: 700-1050
     - X-center: >1000
     - Face height: >140px
   - Include progress bar with tqdm
   - Save face crops to `face_crops/` directory

3. **Third**: Create `requirements.txt`
   - Don't include already-installed packages (insightface, opencv, onnxruntime)
   - Only add: Flask, scikit-learn, hdbscan, tqdm, Pillow

### Testing Phase 1
```bash
# Activate venv
source ~/Documents/HDD/joeworm/face_tagging_project/insightface_env/bin/activate

# Install new dependencies
pip install -r requirements.txt

# Initialize database
python -c "from database import FaceDatabase; db = FaceDatabase(); db.init_database(); print('Database initialized')"

# Test processing on sample image
python process_images.py --input-dir . --db test.db

# Verify results
sqlite3 test.db "SELECT COUNT(*) FROM images;"
sqlite3 test.db "SELECT COUNT(*) FROM faces;"

# Expected: 1 image, ~5 faces (from DSC_7733.jpg with default filters)

# Test with no filtering (should get more faces including background/audience)
python process_images.py --input-dir . --db test_no_filter.db --no-filter
sqlite3 test_no_filter.db "SELECT COUNT(*) FROM faces;"
# Expected: ~12 faces (all detected faces)
```

### Phase 1 Success Criteria
✅ Database file created with all tables  
✅ Can process test image without errors  
✅ Face crops saved to `face_crops/` directory  
✅ Database contains correct number of faces  
✅ Embeddings stored as binary blobs  

---

## Phase 2: Clustering

### Goals
1. Load embeddings from database
2. Cluster faces by similarity
3. Store cluster assignments

### Files to Create
- `cluster_faces.py` - Face clustering with agglomerative clustering

### Build Order
1. **Create** `cluster_faces.py`
   - Load all face embeddings from database
   - Compute cosine similarity matrix
   - Run agglomerative clustering (threshold=0.6)
   - Select representative face for each cluster
   - Save cluster assignments to database

### Testing Phase 2
```bash
# Run clustering on processed faces
python cluster_faces.py --db test.db --threshold 0.6

# Verify results
sqlite3 test.db "SELECT COUNT(*) FROM clusters;"
sqlite3 test.db "SELECT cluster_id, COUNT(*) FROM cluster_faces GROUP BY cluster_id;"

# Expected: Multiple clusters with face counts
```

### Phase 2 Success Criteria
✅ Clustering runs without errors  
✅ Clusters created in database  
✅ Representative faces selected  
✅ Cluster size distribution looks reasonable  

---

## Phase 3: Tagging UI + Search

### Goals
1. Web UI for tagging clusters with names
2. Command-line search tool
3. Annotated image generation

### Files to Create
- `tag_ui.py` - Flask web interface for tagging
- `search.py` - Search and retrieval tool
- `templates/index.html` - Web UI template
- `README.md` - Full usage documentation

### Build Order
1. **Create** `tag_ui.py`
   - Flask app with routes for tagging
   - Show 5 sample faces per cluster
   - Progress tracking
   - Keyboard shortcuts

2. **Create** `templates/index.html`
   - Simple, functional HTML/CSS
   - Form for name input
   - Face image display
   - Progress bar

3. **Create** `search.py`
   - Search by person name
   - Export results to CSV
   - Optional: Generate annotated images

4. **Create** `README.md`
   - Full usage documentation
   - Examples for all commands
   - Workflow guide

### Testing Phase 3
```bash
# Start tagging UI
python tag_ui.py --db test.db

# Open browser to http://localhost:5000
# Tag a cluster with a test name

# Search for tagged person
python search.py --db test.db --name "Test Person"

# Generate annotated images
python search.py --db test.db --name "Test Person" --annotate --output-dir ./results
```

### Phase 3 Success Criteria
✅ Web UI loads and displays clusters  
✅ Can tag clusters with names  
✅ Search returns correct results  
✅ CSV export works  
✅ Annotated images generated correctly  

---

## Full System Test (After All Phases)

```bash
# 1. Process a batch of real images
python process_images.py --input-dir /path/to/photos --batch-size 100

# 2. Cluster all faces
python cluster_faces.py --threshold 0.6

# 3. Tag clusters via web UI
python tag_ui.py
# (Tag people in browser)

# 4. Search for specific person
python search.py --name "John Doe" --output-csv john_results.csv --annotate

# 5. List all tagged people
python search.py --list-people
```

---

## Project Structure (After Completion)

```
~/Documents/HDD/joeworm/face_tagging_project/
├── insightface_env/          # Virtual environment
├── database.py               # Database setup and helpers
├── process_images.py         # Bulk image processing
├── cluster_faces.py          # Face clustering
├── tag_ui.py                 # Web UI for tagging
├── search.py                 # Search and retrieval
├── requirements.txt          # New dependencies
├── README.md                 # Usage documentation
├── PROJECT_SPEC.md           # Technical specification
├── faces.db                  # SQLite database (created at runtime)
├── face_crops/              # Extracted face images (created at runtime)
├── templates/               # Flask templates
│   └── index.html
└── face_tagging.log         # Application logs (created at runtime)
```

---

## Handling Varying Group Sizes

**The system works with any group size** (1 person, 2 people, or 15 people).

**Key points**:
- Filtering is **position-based**, not count-based
- Default filters (Y: 700-1050, X: >1000) work for stage positioning
- If smaller groups have different framing/composition, adjust filters:

**Example scenarios**:
```bash
# Large group shots (default filters)
python process_images.py --input-dir ./large_groups

# Closeup shots (adjust Y range, lower X threshold)
python process_images.py --input-dir ./closeups --y-min 400 --y-max 1400 --x-min 500

# Mixed shots or uncertain (no filtering)
python process_images.py --input-dir ./mixed --no-filter

# Then manually review and delete unwanted faces via tag UI
```

**Recommendation**: 
- Test a few images from each "type" (large group, small group, closeup)
- Use the annotated output to verify filtering works
- Adjust parameters or use --no-filter if needed

---

## Common Issues & Solutions

**Issue**: CUDA errors with onnxruntime (libcublasLt.so.12 not found)  
**What you see**: 
```
[E:onnxruntime:Default, provider_bridge_ort.cc:2364 TryGetProviderInfo_CUDA] 
Failed to load library .../libonnxruntime_providers_cuda.so with error: 
libcublasLt.so.12: cannot open shared object file: No such file or directory
Applied providers: ['CPUExecutionProvider']
```
**Solution Option 1 - Use CPU (easiest)**:
- The code already falls back to CPU automatically
- CPU mode works fine (2-3 hours for 4000 images)
- No action needed, just ignore the CUDA warnings

**Solution Option 2 - Enable GPU (faster)**:
```bash
# Find your CUDA installation
ls /usr/local/ | grep cuda

# Add CUDA libraries to path (adjust version as needed)
export LD_LIBRARY_PATH=/usr/local/cuda-12/lib64:$LD_LIBRARY_PATH

# Or add permanently to activate script:
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12/lib64:$LD_LIBRARY_PATH' >> ~/Documents/HDD/joeworm/face_tagging_project/insightface_env/bin/activate

# Reactivate venv
deactivate
source ~/Documents/HDD/joeworm/face_tagging_project/insightface_env/bin/activate

# Verify CUDA is now available
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
# Should show: ['CUDAExecutionProvider', 'CPUExecutionProvider']
```
**Performance**: GPU reduces processing from ~2-3 hours to ~30-45 minutes for 4000 images, but is not required

**Issue**: Database locked  
**Solution**: Use `timeout` parameter in sqlite3.connect()

**Issue**: Out of memory during clustering  
**Solution**: Process similarity matrix in chunks

**Issue**: Flask static files not found  
**Solution**: Create `static/` directory for face crops, or use absolute paths

**Issue**: Face crops not displaying in UI  
**Solution**: Ensure face_crop_path uses relative path from static directory

---

## Notes for Development

- **Start simple**: Get basic functionality working before adding features
- **Test incrementally**: Test each script as you build it
- **Use existing code**: Reference `extract_table_faces.py` for filtering logic
- **Handle errors**: All scripts should handle common errors gracefully
- **Log everything**: Use Python logging module for debugging

---

## Performance Notes

For 4000 images:
- Processing: ~2-3 hours on CPU
- Clustering: ~5-10 minutes (depends on face count)
- Database size: ~500MB (embeddings are largest component)
- Face crops: ~2-5GB (optional, can be disabled)

---

## Next Steps After Building

1. Test on small dataset (10-50 images)
2. Verify clustering quality
3. Tag a few clusters to test workflow
4. Run search to verify results
5. Process full dataset (3000-4000 images)
6. Complete tagging via web UI
7. Use search tool for queries

---

## Support

For issues or questions:
1. Check `face_tagging.log` for errors
2. Verify database schema with `sqlite3 faces.db .schema`
3. Test with single image before batch processing
4. Use `--help` flag on any script for options

Good luck! 🚀
