import cv2
import logging
import time

from src.face_recognizer import FaceRecognizer
from src.video_stream import VideoStream
from src.logging_config import setup_logging
from src.constants import CAMERA_SOURCE
from src.events import EventManager

logger = logging.getLogger(__name__)

class FacialRecognitionSystem:
    def __init__(self):
        self.camera_source = CAMERA_SOURCE
        self.running = False
        
        self.recognizer = FaceRecognizer()
        self.video_stream = VideoStream(source=self.camera_source)
        self.event_manager = EventManager()
        
        self.frame_count = 0
        self.start_time = time.time()

    def _setup_events(self):
        self.event_manager.register_event(
            "cache_refresh", 
            600, 
            self.recognizer.refresh_cache
        )
        
        self.event_manager.register_event(
            "stats_log", 
            60, 
            self._log_system_stats
        )

    def _log_system_stats(self):
        try:
            current_time = time.time()
            runtime = current_time - self.start_time
            fps = self.frame_count / runtime if runtime > 0 else 0
            
            stats = self.recognizer.get_database_stats()
            
            logger.info(f"System: {fps:.1f} FPS, {self.frame_count} frames, "
                       f"{stats['cached_faces']} cached faces")
                       
        except Exception as e:
            logger.error(f"Error logging stats: {e}")

    def start(self):
        logger.info("Starting Facial Recognition System")
        logger.info(f"Camera source: {self.camera_source}")

        if not self.video_stream.start():
            logger.error("Failed to start video stream")
            return False

        self._setup_events()
        self.event_manager.start()
        
        self.running = True
        self.start_time = time.time()
        
        logger.info("System started successfully")
        return True

    def run(self):
        if not self.start():
            return

        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                if self.recognizer.handle_click(x, y):
                    logger.info(f"Face clicked at ({x}, {y})")

        window_name = "Facial Recognition System"
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window_name, mouse_callback)

        try:
            while self.running:
                frame = self.video_stream.read_latest()
                if frame is None:
                    time.sleep(0.001)
                    continue

                self.frame_count += 1
                
                results = self.recognizer.process_frame(frame)

                if results["faces"]:
                    display_frame = self.recognizer.draw_detections(frame, results)
                else:
                    display_frame = frame
                
                cv2.imshow(window_name, display_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break

        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
        finally:
            self.shutdown()

    def shutdown(self):
        if not self.running:
            return
            
        logger.info("Shutting down system...")
        self.running = False
        
        self.event_manager.stop()
        self.video_stream.stop()
        self.recognizer.cleanup()
        
        cv2.destroyAllWindows()
        
        final_stats = self.recognizer.get_database_stats()
        runtime = time.time() - self.start_time
        avg_fps = self.frame_count / runtime if runtime > 0 else 0
        
        logger.info(f"Final stats: {avg_fps:.1f} avg FPS, {self.frame_count} total frames, "
                   f"{final_stats['total_faces']} total faces, "
                   f"{final_stats['cached_faces']} cached faces")
        
        logger.info("System stopped")

def main():
    setup_logging(level="INFO")
    system = FacialRecognitionSystem()
    system.run()

if __name__ == "__main__":
    main()
