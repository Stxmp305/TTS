import sys, time, threading
sys.path.insert(0, '.')
import alpha_test
import numpy as np
class FakeResponse:
    def __init__(self, lines):
        self._lines = lines
    def iter_lines(self, **kwargs):
        for line in self._lines:
            time.sleep(0.01)
            yield line
    def close(self):
        pass

def fake_post(url, json, stream=True):
    return FakeResponse([b'{"message":{"content":"??????????"}}\n', b'{"done":true}\n'])
alpha_test.requests.post = fake_post
alpha_test.tts_to_numpy_sync = lambda text: (np.zeros(22050, dtype=np.float32), 22050)
class FakeStream:
    def __init__(self, callback=None, blocksize=512, **kwargs):
        self.callback = callback
        self.blocksize = blocksize
        self._stop = threading.Event()
        self._thread = None
    def __enter__(self):
        def run_loop():
            outdata = np.zeros((self.blocksize, 1), dtype=np.float32)
            while not self._stop.is_set():
                try:
                    self.callback(outdata, self.blocksize, None, None)
                except Exception as e:
                    if type(e).__name__ == 'CallbackStop':
                        break
                    raise
                time.sleep(0.01)
        self._thread = threading.Thread(target=run_loop, daemon=True)
        self._thread.start()
        return self
    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        return False
alpha_test.sd.OutputStream = FakeStream
print('Starting run_turn...')
res = alpha_test.run_turn([{'role': 'user', 'content': '?????'}])
print('Result:', res)
