import threading
import time
import logging

logger = logging.getLogger(__name__)

class EventManager:
    def __init__(self):
        self.events = {}
        self.running = False
        self.thread = None

    def register_event(self, name: str, interval: int, callback: callable, *args, **kwargs):
        self.events[name] = {
            'interval': interval,
            'callback': callback,
            'args': args,
            'kwargs': kwargs,
            'last_run': 0,
            'enabled': True
        }
        logger.info(f"Registered event '{name}' with {interval}s interval")

    def start(self):
        if self.running:
            return
        
        self.running = True
        self.thread = threading.Thread(target=self._event_loop, daemon=True)
        self.thread.start()
        logger.info("Event manager started")

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)
        logger.info("Event manager stopped")

    def _event_loop(self):
        while self.running:
            current_time = time.time()
            
            for name, event in self.events.items():
                if not event['enabled']:
                    continue
                    
                if current_time - event['last_run'] >= event['interval']:
                    try:
                        event['callback'](*event['args'], **event['kwargs'])
                        event['last_run'] = current_time
                    except Exception as e:
                        logger.error(f"Event '{name}' failed: {e}")
            
            time.sleep(1)
