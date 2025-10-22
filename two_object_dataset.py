"""
PyTorch Dataset for two-object sketches
"""
import os
import numpy as np
import torch
import json
from torch.utils.data import Dataset, DataLoader


class TwoObjectDataset(Dataset):
    """
    Dataset class for two-object sketches
    """
    
    def __init__(self, data_dir='./data_two_objects', transform=None):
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
        metadata_path = os.path.join(data_dir, 'metadata.json')
        
        if not os.path.exists(sketches_path):
            raise FileNotFoundError(f"Sketches file not found: {sketches_path}")
        if not os.path.exists(labels_path):
            raise FileNotFoundError(f"Labels file not found: {labels_path}")
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        # Load sketches and labels
        self.sketches = np.load(sketches_path)
        self.label_indices = np.load(labels_path)
        
        # Load metadata
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        self.image_size = self.metadata['image_size']
        self.categories = self.metadata['categories']
        self.pairs = [(cat1, cat2) for cat1, cat2 in self.metadata['pairs']]
        
        # Create index to label mapping (inverse of label_to_idx)
        self.idx_to_label = {idx: (cat1, cat2) for (cat1, cat2), idx in 
                            [(tuple(k.split('__')), v) for k, v in self.metadata['label_to_idx'].items()]}
        
        print(f"\nLoaded two-object dataset from {data_dir}")
        print(f"  - Total samples: {len(self.sketches):,}")
        print(f"  - Image size: {self.image_size}x{self.image_size}")
        print(f"  - Number of pairs: {len(self.pairs)}")
        print(f"  - Categories: {', '.join(self.categories)}")
    
    def __len__(self):
        return len(self.sketches)
    
    def __getitem__(self, idx):
        # Get sketch and label
        sketch = self.sketches[idx]
        label_idx = self.label_indices[idx]
        
        # Convert to torch tensor
        sketch = torch.from_numpy(sketch).unsqueeze(0)  # Add channel dimension: (1, 64, 64)
        
        # Apply transform if provided
        if self.transform:
            sketch = self.transform(sketch)
        
        return sketch, label_idx
    
    def get_label_pair(self, label_idx):
        """
        Get the (category1, category2) pair for a given label index
        """
        return self.idx_to_label[int(label_idx)]
    
    def get_text_prompt(self, label_idx):
        """
        Generate a text prompt for a given label index
        """
        cat1, cat2 = self.get_label_pair(label_idx)
        if cat1 == cat2:
            return f"a sketch of two {cat1}s"
        else:
            return f"a sketch of a {cat1} and a {cat2}"


def create_two_object_dataloaders(
    data_dir='./data_two_objects',
    train_split=0.8,
    batch_size=128,
    num_workers=4,
    seed=42
):
    """
    Create train and test dataloaders for two-object dataset
    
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
    full_dataset = TwoObjectDataset(data_dir=data_dir)
    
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

