import cv2
import insightface
from insightface.app import FaceAnalysis
import os

# Initialize InsightFace
print("Initializing InsightFace...")
app = FaceAnalysis(providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

# Load image
img = cv2.imread('DSC_7733.jpg')
print(f"Image shape: {img.shape}")

# Detect all faces
faces = app.get(img)
print(f"Found {len(faces)} total faces")

# Filter for ONLY the 5 table faces - even more restrictive
table_faces = []
for idx, face in enumerate(faces):
    bbox = face.bbox.astype(int)
    center_y = (bbox[1] + bbox[3]) // 2
    center_x = (bbox[0] + bbox[2]) // 2
    height = bbox[3] - bbox[1]

    # Very tight filter: exclude leftmost performer (Face_7) and background
    # Table is Y: 700-1050, X: 1000-4000, faces are 140+px tall
    if 700 < center_y < 1050 and height > 140 and center_x > 1000:
        table_faces.append((idx, face))
        print(f"Table face {len(table_faces)}: Face_{idx}, center_y={center_y}, center_x={center_x}, height={height}px")

# Sort left to right
table_faces.sort(key=lambda x: x[1].bbox[0])

# Create output directory
os.makedirs('face_crops', exist_ok=True)

# Save individual face crops
print(f"\nSaving {len(table_faces)} face crops...")
for i, (original_idx, face) in enumerate(table_faces):
    bbox = face.bbox.astype(int)

    # Add padding around face
    padding = 30
    y1 = max(0, bbox[1] - padding)
    y2 = min(img.shape[0], bbox[3] + padding)
    x1 = max(0, bbox[0] - padding)
    x2 = min(img.shape[1], bbox[2] + padding)

    # Crop face
    face_crop = img[y1:y2, x1:x2]

    # Save with placeholder name
    filename = f'face_crops/person_{i+1}_face{original_idx}.jpg'
    cv2.imwrite(filename, face_crop)
    print(f"  Saved: {filename}")

# Create annotated output with only table faces
output_img = img.copy()
for i, (original_idx, face) in enumerate(table_faces):
    bbox = face.bbox.astype(int)
    cv2.rectangle(output_img, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 5)
    cv2.putText(output_img, f'Person_{i+1}', (bbox[0], bbox[1]-15),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

cv2.imwrite('table_faces_only.jpg', output_img)
print(f"\n✓ Saved annotated image: table_faces_only.jpg")
print(f"✓ Saved {len(table_faces)} face crops to: face_crops/")
