import cv2
import face_recognition
import numpy as np
import logging
import time
import webbrowser
import asyncio
from threading import Lock

from src.constants import FACE_RECOGNITION_THRESHOLD, URL_TEMPLATE, DETECTION_SCALE, SKIP_FRAMES, CACHE_DURATION
from src.database import FaceDatabase

logger = logging.getLogger(__name__)


class FaceRecognizer:
    def __init__(self):
        self.database = FaceDatabase()
        
        self.memory_cache = {}
        self.encoding_cache = []
        self.cache_lock = Lock()
        self.cache_timestamp = 0
        self.cache_duration = CACHE_DURATION
        
        self.clickable_faces = []
        self.frame_skip_counter = 0
        self.skip_frames = SKIP_FRAMES
        self.detection_scale = DETECTION_SCALE
        
        self.last_detections = []
        self.detection_persistence = 3
        
        try:
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                self.use_gpu = True
                logger.info("GPU acceleration enabled")
            else:
                self.use_gpu = False
                logger.info("Using CPU-only processing")
        except:
            self.use_gpu = False
            logger.info("CUDA not available, using CPU")
        
        self._load_faces_to_cache()
        logger.info("Face recognizer initialized")

    def _load_faces_to_cache(self):
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            faces = loop.run_until_complete(self.database.get_all_faces_async())
            loop.close()
            
            with self.cache_lock:
                self.memory_cache.clear()
                self.encoding_cache.clear()
                
                for face in faces:
                    self.memory_cache[face["id"]] = face
                    self.encoding_cache.append(face["encoding"])
                
                self.cache_timestamp = time.time()
            
            logger.info(f"Loaded {len(faces)} faces to memory cache")
            
        except Exception as e:
            logger.error(f"Failed to load faces to cache: {e}")

    def refresh_cache(self):
        current_time = time.time()
        if current_time - self.cache_timestamp > self.cache_duration:
            self._load_faces_to_cache()

    def process_frame(self, frame: np.ndarray) -> dict:
        self.frame_skip_counter += 1
        if self.frame_skip_counter <= self.skip_frames:
            if self.last_detections:
                return {
                    "faces": self.last_detections,
                    "face_locations": [face["location"] for face in self.last_detections],
                    "face_encodings": []
                }
            return {"faces": [], "face_locations": [], "face_encodings": []}

        self.frame_skip_counter = 0

        try:
            small_frame = cv2.resize(frame, (0, 0), fx=self.detection_scale, fy=self.detection_scale)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            face_locations = face_recognition.face_locations(rgb_small_frame, model="hog")

            if not face_locations:
                if self.detection_persistence > 0:
                    self.detection_persistence -= 1
                    if self.last_detections:
                        return {
                            "faces": self.last_detections,
                            "face_locations": [face["location"] for face in self.last_detections],
                            "face_encodings": []
                        }
                
                self.last_detections = []
                self.clickable_faces = []
                return {"faces": [], "face_locations": [], "face_encodings": []}

            self.detection_persistence = 3

            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
            
            face_locations = [(int(top/self.detection_scale), int(right/self.detection_scale), 
                              int(bottom/self.detection_scale), int(left/self.detection_scale)) 
                              for (top, right, bottom, left) in face_locations]

            faces = []
            self.clickable_faces = []

            with self.cache_lock:
                cached_encodings = np.array(self.encoding_cache) if self.encoding_cache else np.array([])

            for i, face_encoding in enumerate(face_encodings):
                best_match_distance = float('inf')
                matched_face = None

                if len(cached_encodings) > 0:
                    distances = face_recognition.face_distance(cached_encodings, face_encoding)
                    best_match_index = np.argmin(distances)
                    best_match_distance = distances[best_match_index]

                    if best_match_distance < FACE_RECOGNITION_THRESHOLD:
                        face_id = list(self.memory_cache.keys())[best_match_index]
                        matched_face = self.memory_cache[face_id]

                if matched_face:
                    face_info = {
                        "id": matched_face["id"],
                        "distance": float(best_match_distance),
                        "confidence": float(1 - best_match_distance),
                        "status": "recognized",
                        "location": face_locations[i]
                    }
                else:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    face_id = loop.run_until_complete(self.database.store_face_async(face_encoding))
                    loop.close()
                    
                    with self.cache_lock:
                        if face_id not in self.memory_cache:
                            new_face = {
                                "id": face_id,
                                "encoding": face_encoding,
                            }
                            self.memory_cache[face_id] = new_face
                            self.encoding_cache.append(face_encoding)

                    face_info = {
                        "id": face_id,
                        "distance": float(best_match_distance) if best_match_distance != float('inf') else 0.0,
                        "confidence": 1.0 - best_match_distance if best_match_distance != float('inf') else 1.0,
                        "status": "new",
                        "location": face_locations[i]
                    }

                faces.append(face_info)
                self.clickable_faces.append(face_info)

            results = {
                "faces": faces,
                "face_locations": face_locations,
                "face_encodings": face_encodings,
            }
            
            self.last_detections = faces
            self.detection_persistence = 3
            
            return results

        except Exception as e:
            logger.error(f"Error processing frame: {e}")
            return {"faces": [], "face_locations": [], "face_encodings": []}

    def draw_detections(self, frame: np.ndarray, results: dict) -> np.ndarray:
        try:
            display_frame = frame.copy()
            
            for face in results.get("faces", []):
                top, right, bottom, left = face["location"]
                
                color = (0, 255, 0) if face["status"] == "recognized" else (0, 165, 255)
                label = f"ID: {face['id'][:8]} ({face['confidence']:.2f})"
                if face["status"] == "new":
                    label = f"New: {face['id'][:8]}"
                
                click_text = "Click to open"
                
                cv2.rectangle(display_frame, (left, top), (right, bottom), color, 2)
                
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                click_size = cv2.getTextSize(click_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                
                total_height = label_size[1] + click_size[1] + 15
                max_width = max(label_size[0], click_size[0])
                
                cv2.rectangle(display_frame, (left, top - total_height), 
                             (left + max_width + 10, top), color, -1)
                
                cv2.putText(display_frame, label, (left + 5, top - click_size[1] - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(display_frame, click_text, (left + 5, top - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            return display_frame
            
        except Exception as e:
            logger.error(f"Error drawing detections: {e}")
            return frame

    def handle_click(self, x: int, y: int) -> bool:
        try:
            for face in self.clickable_faces:
                top, right, bottom, left = face["location"]
                
                if left <= x <= right and top <= y <= bottom:
                    face_id = face["id"]
                    url = URL_TEMPLATE.format(encoding=face_id)
                    
                    webbrowser.open(url)
                    logger.info(f"Opened URL for face {face_id[:8]}: {url}")
                    return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error handling click: {e}")
            return False

    def get_database_stats(self) -> dict:
        try:
            with self.cache_lock:
                cache_size = len(self.memory_cache)
            
            total_faces = self.database.get_face_count()
            
            return {
                "total_faces": total_faces,
                "cached_faces": cache_size,
                "gpu_enabled": self.use_gpu
            }
            
        except Exception as e:
            logger.error(f"Error getting database stats: {e}")
            return {"total_faces": 0, "cached_faces": 0, "gpu_enabled": False}

    def cleanup(self):
        self.database.cleanup()
