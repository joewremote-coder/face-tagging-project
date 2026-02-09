# Instructions for Claude Code

## Project Overview
Build a face recognition and tagging system to process 3000-4000 group photos from stage events. This is a **3-phase project** - build and test each phase before proceeding to the next.

## Your Task
Create all the Python scripts described in `PROJECT_SPEC.md` following the incremental approach in `CLAUDE_CODE_SETUP.md`.

## Working Directory
`~/Documents/HDD/joeworm/face_tagging_project/`

## Existing Resources
- **Virtual environment**: `insightface_env` (located in project directory)
- **Reference script**: `extract_table_faces.py` (contains proven face filtering logic - copy to project directory)
- **Test image**: `DSC_7733.jpg` (copy to project directory for testing)
- **Example data**: `face_metadata.json` (reference for data structures - copy to project directory)

## Build Order

### Phase 1: Database + Processing (Build This First)

**Step 1**: Create `database.py`
- Implement full database schema from PROJECT_SPEC.md
- Add all helper functions for CRUD operations
- Use SQLite3 with proper error handling
- Test: Verify tables are created correctly

**Step 2**: Create `process_images.py`
- Use the existing `insightface_env` virtual environment
- **CRITICAL**: Copy the filtering logic from `extract_table_faces.py`:
  ```python
  # Default filtering parameters (proven on large groups):
  if (700 < center_y < 1050 and    # Y-position of stage
      height > 140 and              # Minimum face size  
      center_x > 1000):             # Exclude far left
  ```
- **IMPORTANT**: Make filtering parameters configurable via command-line arguments:
  ```
  --y-min INT          Y-axis minimum (default: 700)
  --y-max INT          Y-axis maximum (default: 1050)
  --x-min INT          X-axis minimum (default: 1000)
  --face-height-min    Minimum face height (default: 140)
  --no-filter          Disable filtering (detect all faces)
  ```
  This allows adjusting filters for smaller groups or different framing
- Add progress bar with `tqdm`
- Support batch processing (default 100 images)
- Save face crops to `face_crops/` directory
- Handle errors gracefully (log and continue)

**Step 3**: Create `requirements.txt`
- Only include NEW dependencies (Flask, scikit-learn, hdbscan, tqdm, Pillow)
- DO NOT include insightface, opencv-python, onnxruntime-gpu (already installed)

**Test Phase 1**:
```bash
source insightface_env/bin/activate
pip install -r requirements.txt
python -c "from database import FaceDatabase; db = FaceDatabase(); db.init_database()"
python process_images.py --input-dir . --db test.db
```

**Expected Results**:
- `test.db` created with all tables
- `face_crops/` directory with 5 face images
- Console shows: "Processed 1 images, detected 5 stage faces"

### Phase 2: Clustering (Build After Phase 1 Works)

**Step 4**: Create `cluster_faces.py`
- Load embeddings from database
- Compute cosine similarity matrix
- Use Agglomerative Clustering with threshold=0.6
- Select representative face for each cluster
- Store results in database

**Test Phase 2**:
```bash
python cluster_faces.py --db test.db --threshold 0.6
```

### Phase 3: UI + Search (Build After Phase 2 Works)

**Step 5**: Create `tag_ui.py` and `templates/index.html`
- Flask web interface for tagging clusters
- Show 5 sample faces per cluster
- Simple, functional HTML/CSS (see spec for template)
- Keyboard shortcuts (Enter, S, N)

**Step 6**: Create `search.py`
- Search by person name
- Export to CSV
- Optional: Generate annotated images

**Step 7**: Create `README.md`
- Full usage documentation
- Example commands
- Workflow guide

## Key Requirements

1. **Use existing filtering parameters** - Don't change the Y/X/height thresholds
2. **Error handling** - Log errors, don't crash on bad images
3. **Progress tracking** - Use tqdm for all long operations
4. **Test incrementally** - Test each script before building the next
5. **Follow the spec** - All database schemas and function signatures in PROJECT_SPEC.md

## Testing Protocol

**Before testing, fix GPU support (optional but recommended)**:
```bash
# Add CUDA to library path for GPU acceleration
export LD_LIBRARY_PATH=/usr/local/cuda-12/lib64:$LD_LIBRARY_PATH

# Or add to venv activation permanently:
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12/lib64:$LD_LIBRARY_PATH' >> ~/Documents/HDD/joeworm/face_tagging_project/insightface_env/bin/activate

# Verify GPU is available
python -c "import onnxruntime as ort; print('GPU available' if 'CUDAExecutionProvider' in ort.get_available_providers() else 'CPU only')"
```
**Note**: CPU mode works fine (just slower). Code falls back automatically if GPU unavailable.

After creating each script:
1. Run it with the test image (`DSC_7733.jpg`)
2. Verify the output matches expectations
3. Check the database has correct data
4. Only proceed to next script if tests pass

## Success Criteria

**Phase 1 Complete**:
- ✅ Database initialized with all tables
- ✅ Test image processed successfully
- ✅ 5 face crops saved
- ✅ Embeddings stored in database

**Phase 2 Complete**:
- ✅ Clustering runs without errors
- ✅ Clusters created in database
- ✅ Representative faces selected

**Phase 3 Complete**:
- ✅ Web UI loads and works
- ✅ Can tag clusters
- ✅ Search returns correct results

## Files You Will Create

```
database.py           # Phase 1
process_images.py     # Phase 1  
requirements.txt      # Phase 1
cluster_faces.py      # Phase 2
tag_ui.py            # Phase 3
search.py            # Phase 3
templates/index.html # Phase 3
README.md            # Phase 3
```

## Important Notes

- **Don't modify the existing files** (extract_table_faces.py, face_metadata.json, etc.)
- **Use the existing venv** - Don't create a new one
- **Test with DSC_7733.jpg first** - Before processing thousands of images
- **Follow the build order** - Don't skip ahead to Phase 2 or 3 until Phase 1 works

## Start Here

Begin by creating `database.py` with all the schema and helper functions from PROJECT_SPEC.md. Test it by initializing the database and verifying all tables are created.

Then move to `process_images.py` and test with the sample image.

Good luck! Let me know if you have any questions about the requirements.
