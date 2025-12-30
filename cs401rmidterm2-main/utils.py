import time
import pickle
import os

def timing(f, display=True):
    """Decorator to time functions"""
    def wrap(*args, **kwargs):
        start_time = time.time()
        result = f(*args, **kwargs)
        end_time = time.time()
        if display:
            print(f'Function {f.__name__} took {(end_time - start_time):.4f} seconds')
        return result
    return wrap

class Model:
    def __init__(self, filename):
        self.filename = filename
    def save(self, data):
        with open(self.filename, 'wb') as f:
            pickle.dump(data, f)
    def load(self):
        if not os.path.exists(self.filename):
            return None
        with open(self.filename, 'rb') as f:
            return pickle.load(f)