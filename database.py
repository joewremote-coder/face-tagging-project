"""
Face Recognition Tagging System - Database Module

SQLite database for storing images, faces, embeddings, clusters, and tags.
"""

import sqlite3
import numpy as np
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class FaceDatabase:
    def __init__(self, db_path='faces.db'):
        """Initialize database connection and create tables."""
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.init_database()

    def init_database(self):
        """Create all tables and indexes."""
        cursor = self.conn.cursor()

        cursor.executescript("""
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
                processing_status TEXT DEFAULT 'pending'
            );

            -- Faces table
            CREATE TABLE IF NOT EXISTS faces (
                face_id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_id INTEGER NOT NULL,
                person_id INTEGER,
                bbox_x1 INTEGER NOT NULL,
                bbox_y1 INTEGER NOT NULL,
                bbox_x2 INTEGER NOT NULL,
                bbox_y2 INTEGER NOT NULL,
                center_x INTEGER NOT NULL,
                center_y INTEGER NOT NULL,
                face_width INTEGER NOT NULL,
                face_height INTEGER NOT NULL,
                embedding BLOB NOT NULL,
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

            -- Cluster membership table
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
                operation TEXT NOT NULL,
                status TEXT NOT NULL,
                message TEXT,
                details TEXT
            );

            -- Indexes for performance
            CREATE INDEX IF NOT EXISTS idx_faces_person_id ON faces(person_id);
            CREATE INDEX IF NOT EXISTS idx_faces_image_id ON faces(image_id);
            CREATE INDEX IF NOT EXISTS idx_cluster_faces_cluster ON cluster_faces(cluster_id);
            CREATE INDEX IF NOT EXISTS idx_cluster_faces_face ON cluster_faces(face_id);
            CREATE INDEX IF NOT EXISTS idx_images_status ON images(processing_status);
        """)

        self.conn.commit()
        logger.info("Database initialized: %s", self.db_path)

    def add_image(self, filepath, width, height, date_taken=None):
        """Add image record, return image_id."""
        cursor = self.conn.cursor()
        cursor.execute(
            """INSERT INTO images (filepath, filename, width, height, date_taken)
               VALUES (?, ?, ?, ?, ?)""",
            (str(filepath), Path(filepath).name, width, height, date_taken)
        )
        self.conn.commit()
        return cursor.lastrowid

    def add_face(self, image_id, bbox, embedding, confidence, face_crop_path=None):
        """Add face record with embedding, return face_id.

        Args:
            image_id: ID of the parent image
            bbox: Tuple of (x1, y1, x2, y2)
            embedding: numpy array (512 floats)
            confidence: Detection confidence score
            face_crop_path: Path to saved face crop image
        """
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        face_width = x2 - x1
        face_height = y2 - y1

        cursor = self.conn.cursor()
        cursor.execute(
            """INSERT INTO faces (image_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                                  center_x, center_y, face_width, face_height,
                                  embedding, detection_confidence, face_crop_path)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (image_id, int(x1), int(y1), int(x2), int(y2),
             int(center_x), int(center_y), int(face_width), int(face_height),
             self.save_embedding(embedding), float(confidence), face_crop_path)
        )
        self.conn.commit()
        return cursor.lastrowid

    def get_image_by_path(self, filepath):
        """Get image record by filepath."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM images WHERE filepath = ?", (str(filepath),))
        return cursor.fetchone()

    def get_faces_by_image(self, image_id):
        """Get all faces for an image."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM faces WHERE image_id = ?", (image_id,))
        return cursor.fetchall()

    def get_all_faces(self):
        """Get all face records with embeddings."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM faces")
        return cursor.fetchall()

    def update_image_status(self, image_id, status, total_faces=None):
        """Update processing status."""
        cursor = self.conn.cursor()
        if total_faces is not None:
            cursor.execute(
                "UPDATE images SET processing_status = ?, total_faces = ? WHERE image_id = ?",
                (status, total_faces, image_id)
            )
        else:
            cursor.execute(
                "UPDATE images SET processing_status = ? WHERE image_id = ?",
                (status, image_id)
            )
        self.conn.commit()

    def save_embedding(self, embedding):
        """Convert numpy array to binary blob for storage."""
        return np.array(embedding, dtype=np.float32).tobytes()

    def load_embedding(self, blob):
        """Convert binary blob back to numpy array."""
        return np.frombuffer(blob, dtype=np.float32)

    def log_operation(self, operation, status, message, details=None):
        """Log processing operations."""
        details_str = json.dumps(details) if details else None
        cursor = self.conn.cursor()
        cursor.execute(
            """INSERT INTO processing_log (operation, status, message, details)
               VALUES (?, ?, ?, ?)""",
            (operation, status, message, details_str)
        )
        self.conn.commit()

    def get_unprocessed_images(self):
        """Get images with status='pending'."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM images WHERE processing_status = 'pending'")
        return cursor.fetchall()

    def get_processing_stats(self):
        """Get summary statistics."""
        cursor = self.conn.cursor()
        stats = {}

        cursor.execute("SELECT COUNT(*) FROM images")
        stats['total_images'] = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM images WHERE processing_status = 'completed'")
        stats['processed_images'] = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM faces")
        stats['total_faces'] = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM clusters")
        stats['total_clusters'] = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM people")
        stats['total_people'] = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM clusters WHERE is_tagged = 1")
        stats['tagged_clusters'] = cursor.fetchone()[0]

        return stats

    def close(self):
        """Close database connection."""
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    db = FaceDatabase('test_init.db')
    print("Database tables created successfully.")
    stats = db.get_processing_stats()
    print(f"Stats: {stats}")
    db.close()
    # Clean up test db
    Path('test_init.db').unlink()
    print("Test database removed.")
