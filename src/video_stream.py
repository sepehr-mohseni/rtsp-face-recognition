import cv2
import threading
import time
import logging
import numpy as np
from collections import deque

logger = logging.getLogger(__name__)


class VideoStream:
    def __init__(self, source=0):
        self.source = source
        self.cap = None
        self.running = False
        self.thread = None
        
        self.frame_buffer = deque(maxlen=3)
        self.lock = threading.Lock()
        
        self.target_fps = 30
        self.frame_time = 1.0 / self.target_fps
        
        self.buffer_size = 1

    def start(self) -> bool:
        try:
            self.cap = cv2.VideoCapture(self.source)

            if not self.cap.isOpened():
                logger.error(f"Failed to open video source: {self.source}")
                return False

            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)
            
            if isinstance(self.source, int):
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            elif isinstance(self.source, str) and 'rtsp' in self.source:
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'H264'))
            else:
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

            self.running = True
            self.thread = threading.Thread(target=self._capture_frames, daemon=True)
            self.thread.start()

            return True

        except Exception as e:
            logger.error(f"Failed to start video stream: {e}")
            return False

    def _capture_frames(self):
        last_frame_time = time.time()
        
        while self.running:
            try:
                current_time = time.time()
                
                ret, frame = self.cap.read()
                if ret:
                    time_diff = current_time - last_frame_time
                    if time_diff < self.frame_time * 0.8:
                        continue
                    
                    last_frame_time = current_time
                    
                    with self.lock:
                        self.frame_buffer.append(frame)
                else:
                    time.sleep(0.001)

            except Exception as e:
                logger.error(f"Frame capture error: {e}")
                time.sleep(0.01)
    def read(self) -> np.ndarray | None:
        with self.lock:
            if self.frame_buffer:
                return self.frame_buffer[-1].copy()
            return None

    def read_latest(self) -> np.ndarray | None:
        with self.lock:
            if self.frame_buffer:
                frame = self.frame_buffer[-1].copy()
                self.frame_buffer.clear()
                return frame
            return None

    def stop(self):
        self.running = False

        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2)

        if self.cap:
            self.cap.release()

    def is_running(self) -> bool:
        return self.running and self.cap and self.cap.isOpened()


