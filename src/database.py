import sqlite3
import logging
import numpy as np
import threading
import asyncio
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from ulid import ULID
from src.constants import DATABASE_PATH

logger = logging.getLogger(__name__)


class FaceDatabase:
    def __init__(self, db_path: Path = DATABASE_PATH):
        self.db_path = db_path
        self.connection_pool = []
        self.pool_lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=4)
        self._init_database()

    def _init_database(self):
        try:
            conn = sqlite3.connect(self.db_path)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA cache_size=20000")
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS faces (
                    id TEXT PRIMARY KEY,
                    encoding BLOB NOT NULL
                )
            """)
            
            conn.execute("CREATE INDEX IF NOT EXISTS idx_id ON faces(id)")
            
            conn.commit()
            conn.close()
            logger.info("Database initialized")
            
        except Exception as e:
            logger.error(f"Database initialization failed: {e}")
            raise

    def _get_connection(self):
        with self.pool_lock:
            if self.connection_pool:
                return self.connection_pool.pop()
        
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _return_connection(self, conn):
        with self.pool_lock:
            if len(self.connection_pool) < 10:
                self.connection_pool.append(conn)
            else:
                conn.close()

    def generate_face_id(self) -> str:
        return str(ULID())

    async def store_face_async(self, encoding: np.ndarray) -> str:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, self._store_face_sync, encoding)

    def _store_face_sync(self, encoding: np.ndarray) -> str:
        try:
            face_id = self.generate_face_id()
            conn = self._get_connection()
            encoding_blob = encoding.astype(np.float32).tobytes()

            conn.execute(
                "INSERT OR REPLACE INTO faces (id, encoding) VALUES (?, ?)",
                (face_id, encoding_blob),
            )
            conn.commit()
            self._return_connection(conn)
            return face_id

        except Exception as e:
            logger.error(f"Failed to store face: {e}")
            if 'conn' in locals():
                conn.close()
            return ""

    def store_face(self, encoding: np.ndarray) -> str:
        return self._store_face_sync(encoding)

    async def get_face_async(self, face_id: str) -> dict | None:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, self._get_face_sync, face_id)

    def _get_face_sync(self, face_id: str) -> dict | None:
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, encoding FROM faces WHERE id = ?",
                (face_id,),
            )

            row = cursor.fetchone()
            if row:
                encoding = np.frombuffer(row[1], dtype=np.float32)
                result = {
                    "id": row[0],
                    "encoding": encoding,
                }
                self._return_connection(conn)
                return result
            
            self._return_connection(conn)
            return None

        except Exception as e:
            logger.error(f"Failed to get face: {e}")
            if 'conn' in locals():
                conn.close()
            return None

    def get_face(self, face_id: str) -> dict | None:
        return self._get_face_sync(face_id)

    async def get_all_faces_async(self) -> list[dict]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, self._get_all_faces_sync)

    def _get_all_faces_sync(self) -> list[dict]:
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT id, encoding FROM faces")

            faces = []
            for row in cursor.fetchall():
                try:
                    encoding = np.frombuffer(row[1], dtype=np.float32)
                    faces.append({
                        "id": row[0],
                        "encoding": encoding,
                    })
                except Exception as row_error:
                    logger.error(f"Error processing face row: {row_error}")
                    continue

            self._return_connection(conn)
            return faces

        except Exception as e:
            logger.error(f"Failed to get all faces: {e}")
            if 'conn' in locals():
                conn.close()
            return []

    def get_all_faces(self) -> list[dict]:
        return self._get_all_faces_sync()

    def get_face_count(self) -> int:
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM faces")
            result = cursor.fetchone()
            count = result[0] if result else 0
            self._return_connection(conn)
            return count
        except Exception as e:
            logger.error(f"Failed to get face count: {e}")
            return 0

    def cleanup(self):
        for conn in self.connection_pool:
            conn.close()
