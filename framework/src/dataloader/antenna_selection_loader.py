import numpy as np

from core.model_spec import Model_Spec
from .base import DataLoader


class AntennaSelectionLoader(DataLoader):
    def __init__(self, model_spec: Model_Spec, dataset_path: str, **kwargs):
        self.input_name = next(iter(model_spec.input_shapes))
        self.input_transform = kwargs.get("input_transform")
        
        # load dataset
        self.samples = np.memmap(dataset_path, dtype="<f8", mode="r").reshape(-1, 256)
        self.total_samples = len(self.samples)
        self.current_idx = 0

    # read one by one 
    def load_single(self):
        if self.current_idx >= self.total_samples:
            raise StopIteration
        sample = self.load_by_index(self.current_idx)
        self.current_idx += 1
        return sample

    # read batches
    def load_batch(self, batch_size):
        remaining = self.total_samples - self.current_idx
        return [self.load_single() for _ in range(min(batch_size, remaining))]

    # read a sample by index without advancing the cursor.
    def load_by_index(self, index):
        inputs = {self.input_name: self.preprocess(self.samples[index])}
        if self.input_transform is not None:
            inputs = self.input_transform(inputs)
        return {"input": inputs, "label": None}

    def get_labels(self):
        return None

    def get_metadata(self):
        return {"total_samples": self.total_samples}

    def preprocess(self, raw_input):
        return raw_input.astype(np.float32)
