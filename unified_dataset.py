"""
PyTorch Dataset for unified sketches (single + two-object)
"""
import os
import numpy as np
import torch
import json
from torch.utils.data import Dataset, DataLoader


class UnifiedSketchDataset(Dataset):
    """
    Dataset class for unified sketches containing both single and two-object sketches
    """
    
    def __init__(self, data_dir='./data_unified', transform=None):
        """
        Args:
            data_dir: Directory containing the dataset files
            transform: Optional transform to apply to images
        """
        self.data_dir = data_dir
        self.transform = transform
        
        # Load data
        sketches_path = os.path.join(data_dir, 'sketches.npy')
        labels_path = os.path.join(data_dir, 'label_indices.npy')
        types_path = os.path.join(data_dir, 'sketch_types.npy')
        metadata_path = os.path.join(data_dir, 'metadata.json')
        
        if not os.path.exists(sketches_path):
            raise FileNotFoundError(f"Sketches file not found: {sketches_path}")
        if not os.path.exists(labels_path):
            raise FileNotFoundError(f"Labels file not found: {labels_path}")
        if not os.path.exists(types_path):
            raise FileNotFoundError(f"Types file not found: {types_path}")
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        # Load sketches, labels, and types
        self.sketches = np.load(sketches_path)
        self.label_indices = np.load(labels_path)
        self.sketch_types = np.load(types_path)  # 0=single, 1=two-object
        
        # Load metadata
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        self.image_size = self.metadata['image_size']
        self.categories = self.metadata['categories']
        
        # Create reverse mapping: idx -> label
        self.idx_to_label = {v: k for k, v in self.metadata['label_to_idx'].items()}
        
        # Statistics
        self.num_single = int(np.sum(self.sketch_types == 0))
        self.num_two = int(np.sum(self.sketch_types == 1))
        
        print(f"\nLoaded unified dataset from {data_dir}")
        print(f"  - Total samples: {len(self.sketches):,}")
        print(f"  - Single-object samples: {self.num_single:,}")
        print(f"  - Two-object samples: {self.num_two:,}")
        print(f"  - Image size: {self.image_size}x{self.image_size}")
        print(f"  - Categories: {', '.join(self.categories)}")
    
    def __len__(self):
        return len(self.sketches)
    
    def __getitem__(self, idx):
        # Get sketch, label, and type
        sketch = self.sketches[idx]
        label_idx = self.label_indices[idx]
        sketch_type = self.sketch_types[idx]
        
        # Convert to torch tensor
        sketch = torch.from_numpy(sketch).unsqueeze(0)  # Add channel dimension: (1, 64, 64)
        
        # Apply transform if provided
        if self.transform:
            sketch = self.transform(sketch)
        
        return sketch, label_idx, sketch_type
    
    def get_label_string(self, label_idx):
        """
        Get the label string for a given label index
        Returns either "category" for single or "cat1__cat2" for pairs
        """
        return self.idx_to_label[int(label_idx)]
    
    def is_single_object(self, idx):
        """
        Check if a sample is a single-object sketch
        """
        return self.sketch_types[idx] == 0
    
    def is_two_object(self, idx):
        """
        Check if a sample is a two-object sketch
        """
        return self.sketch_types[idx] == 1
    
    def get_text_prompt(self, label_idx):
        """
        Generate a text prompt for a given label index
        """
        label_str = self.get_label_string(label_idx)
        
        if '__' in label_str:
            # Two-object label
            cat1, cat2 = label_str.split('__')
            if cat1 == cat2:
                return f"a sketch of two {cat1}s"
            else:
                return f"a sketch of a {cat1} and a {cat2}"
        else:
            # Single-object label
            return f"a sketch of a {label_str}"


def create_unified_dataloaders(
    data_dir='./data_unified',
    train_split=0.8,
    batch_size=128,
    num_workers=4,
    seed=42
):
    """
    Create train and test dataloaders for unified dataset
    
    Args:
        data_dir: Directory containing the dataset
        train_split: Fraction of data to use for training
        batch_size: Batch size
        num_workers: Number of dataloader workers
        seed: Random seed for reproducibility
    
    Returns:
        train_loader, test_loader, dataset
    """
    # Load full dataset
    full_dataset = UnifiedSketchDataset(data_dir=data_dir)
    
    # Split into train and test
    total_size = len(full_dataset)
    train_size = int(train_split * total_size)
    test_size = total_size - train_size
    
    torch.manual_seed(seed)
    train_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, test_size]
    )
    
    print(f"\nDataset split:")
    print(f"  - Train: {len(train_dataset):,} samples")
    print(f"  - Test: {len(test_dataset):,} samples")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader, full_dataset

