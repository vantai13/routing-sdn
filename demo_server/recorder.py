# demo_server/recorder.py
"""
Recorder — ghi/replay session để demo an toàn.

USE CASE:
1. Pre-demo: chạy live, ghi 3-5 sessions tốt nhất → save JSON
2. Demo: nếu Mininet gặp vấn đề, click "Replay Mode" → load JSON
        → frontend nhận events giống hệt live mode
3. Khi thầy hỏi "đây có phải fake không?" → switch sang live demo

NGUYÊN TẮC:
- Recording = list các (event_name, data, timestamp)
- Replay = re-emit events theo timing gốc
- Format JSON đơn giản → có thể version control, share giữa máy
"""

import json
import os
import time
from datetime import datetime
from typing import Callable, Optional

RECORDINGS_DIR = os.path.join(os.path.dirname(__file__), 'recordings')


class SessionRecorder:
    """Ghi lại events của 1 demo session để replay sau."""
    
    def __init__(self, session_name: str):
        self.session_name = session_name
        self.events = []
        self.start_time = time.time()
        os.makedirs(RECORDINGS_DIR, exist_ok=True)
    
    def record(self, event_name: str, data: dict):
        """Ghi 1 event với timestamp tương đối."""
        self.events.append({
            'event'    : event_name,
            'data'     : data,
            'timestamp': round(time.time() - self.start_time, 3),
        })
    
    def save(self) -> str:
        """Lưu xuống disk, return filepath."""
        filename = f'{self.session_name}_{datetime.now():%Y%m%d_%H%M%S}.json'
        filepath = os.path.join(RECORDINGS_DIR, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump({
                'session_name': self.session_name,
                'recorded_at' : datetime.now().isoformat(),
                'duration'    : round(time.time() - self.start_time, 3),
                'n_events'    : len(self.events),
                'events'      : self.events,
            }, f, indent=2, ensure_ascii=False)
        return filepath


class SessionReplayer:
    """Replay session đã ghi với timing gốc."""
    
    def __init__(self, recording_filepath: str):
        with open(recording_filepath, encoding='utf-8') as f:
            self.data = json.load(f)
        self.events = self.data['events']
    
    def replay(self, emit_callback: Callable, 
               speed_multiplier: float = 1.0):
        """
        Replay events qua emit_callback.
        
        Args:
            emit_callback: function(event_name, data)
            speed_multiplier: 2.0 = chạy nhanh gấp 2, 0.5 = chậm một nửa
        """
        last_ts = 0.0
        for evt in self.events:
            wait = (evt['timestamp'] - last_ts) / speed_multiplier
            if wait > 0:
                time.sleep(wait)
            emit_callback(evt['event'], evt['data'])
            last_ts = evt['timestamp']


def list_recordings() -> list:
    """List tất cả recordings có sẵn."""
    if not os.path.exists(RECORDINGS_DIR):
        return []
    
    recordings = []
    for fname in sorted(os.listdir(RECORDINGS_DIR)):
        if fname.endswith('.json'):
            filepath = os.path.join(RECORDINGS_DIR, fname)
            try:
                with open(filepath, encoding='utf-8') as f:
                    data = json.load(f)
                recordings.append({
                    'filename'    : fname,
                    'session_name': data.get('session_name', '?'),
                    'recorded_at' : data.get('recorded_at', '?'),
                    'duration'    : data.get('duration', 0),
                    'n_events'    : data.get('n_events', 0),
                })
            except Exception as e:
                print(f'[Recorder] Skip {fname}: {e}')
    
    return recordings