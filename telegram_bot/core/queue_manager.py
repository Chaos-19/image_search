import asyncio
import time
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)

class QueueManager:
    """
    Manages access to the shared model resource.
    Provides queue position and estimated wait time.
    """
    
    def __init__(self, average_processing_time: float = 10.0):
        self._lock = asyncio.Lock()
        self._waiters: List[int] = []  # List of user_ids waiting
        self._processing_times: List[float] = []
        self._avg_time = average_processing_time
        self._current_start_time = 0.0

    async def acquire(self, user_id: int) -> Tuple[int, float]:
        """
        Acquire the lock.
        Returns: (queue_position, estimated_wait_time)
        """
        # Add to waiters list
        if user_id not in self._waiters:
            self._waiters.append(user_id)
            
        position = self._waiters.index(user_id)
        
        # Calculate estimated wait time
        # If someone is currently processing, add remaining time
        current_wait = 0.0
        if self._lock.locked() and self._current_start_time > 0:
            elapsed = time.time() - self._current_start_time
            remaining = max(0.0, self._avg_time - elapsed)
            current_wait += remaining
            
        # Add time for people ahead in queue
        # position 0 means you are next (after current)
        current_wait += position * self._avg_time
        
        return position + 1, current_wait

    async def wait_for_turn(self, user_id: int):
        """
        Wait until it's this user's turn.
        """
        # This is a simplified approach. 
        # In a real strict queue, we'd need a Condition or per-user Futures.
        # But asyncio.Lock is FIFO for waiters.
        # So we just await the lock.
        await self._lock.acquire()
        
        # Once acquired, we are processing
        if user_id in self._waiters:
            self._waiters.remove(user_id)
        self._current_start_time = time.time()

    def release(self):
        """
        Release the lock and update stats.
        """
        if self._current_start_time > 0:
            duration = time.time() - self._current_start_time
            self._processing_times.append(duration)
            # Keep last 10 times
            if len(self._processing_times) > 10:
                self._processing_times.pop(0)
            
            # Update average (simple moving average)
            if self._processing_times:
                self._avg_time = sum(self._processing_times) / len(self._processing_times)
                
        self._current_start_time = 0.0
        if self._lock.locked():
            self._lock.release()

    def get_status(self) -> Tuple[int, float]:
        """
        Get current queue status.
        Returns: (queue_size, estimated_wait_for_new_user)
        """
        size = len(self._waiters)
        est_time = size * self._avg_time
        if self._lock.locked() and self._current_start_time > 0:
             elapsed = time.time() - self._current_start_time
             remaining = max(0.0, self._avg_time - elapsed)
             est_time += remaining
        return size, est_time
