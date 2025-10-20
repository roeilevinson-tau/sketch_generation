"""
Custom PyTorch Dataset for QuickDraw sketches
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset


class QuickDrawDataset(Dataset):
    """
    Dataset class for QuickDraw sketches stored as .npy files
    Upscales original 28x28 images to 64x64
    """
    
    def __init__(self, data_dir, categories=None, max_samples_per_category=None, transform=None, image_size=64):
        """
        Args:
            data_dir: Directory containing .npy files
            categories: List of category names (file names without .npy). If None, loads all .npy files
            max_samples_per_category: Maximum number of samples to load per category
            transform: Optional transform to apply to images
            image_size: Size to resize images to (default: 64x64)
        """
        self.image_size = image_size
        self.data_dir = data_dir
        self.transform = transform
        
        # Auto-detect categories if not provided
        if categories is None:
            categories = [f.replace('.npy', '') for f in os.listdir(data_dir) 
                         if f.endswith('.npy')]
            categories.sort()
        
        self.categories = categories
        self.num_classes = len(categories)
        self.category_to_idx = {cat: idx for idx, cat in enumerate(categories)}
        
        print(f"Loading QuickDraw dataset from {data_dir}")
        print(f"Categories: {', '.join(categories)}")
        
        # Load all data
        self.data = []
        self.labels = []
        
        for idx, category in enumerate(categories):
            filepath = os.path.join(data_dir, f"{category}.npy")
            
            if not os.path.exists(filepath):
                raise FileNotFoundError(f"File not found: {filepath}")
            
            # Load category data
            category_data = np.load(filepath)
            
            # Limit samples if specified
            if max_samples_per_category is not None:
                category_data = category_data[:max_samples_per_category]
            
            num_samples = len(category_data)
            print(f"  {category}: {num_samples:,} samples")
            
            # Add to dataset
            self.data.append(category_data)
            self.labels.extend([idx] * num_samples)
        
        # Concatenate all data
        self.data = np.vstack(self.data)  # Shape: (total_samples, 784)
        self.labels = np.array(self.labels)
        
        print(f"\nTotal samples: {len(self.data):,}")
        print(f"Data shape: {self.data.shape}")
        print(f"Data type: {self.data.dtype}")
        print(f"Value range: [{self.data.min()}, {self.data.max()}]")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        # Get image and label
        image = self.data[idx]  # Shape: (784,)
        label = self.labels[idx]
        
        # Reshape to 28x28
        image = image.reshape(28, 28)
        
        # Convert to float32 and normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Convert to torch tensor and add channel dimension
        image = torch.from_numpy(image).unsqueeze(0)  # Shape: (1, 28, 28)
        
        # Upscale to target size (e.g., 64x64) using bilinear interpolation
        if self.image_size != 28:
            image = torch.nn.functional.interpolate(
                image.unsqueeze(0),  # Add batch dimension for interpolate
                size=(self.image_size, self.image_size),
                mode='bilinear',
                align_corners=False
            ).squeeze(0)  # Remove batch dimension
        
        # Apply transform if provided
        if self.transform:
            image = self.transform(image)
        
        return image, label


def create_quickdraw_dataloaders(
    data_dir='./data',
    categories=None,
    train_split=0.8,
    batch_size=128,
    max_samples_per_category=None,
    num_workers=4,
    seed=42,
    image_size=64
):
    """
    Create train and test dataloaders for QuickDraw dataset
    
    Args:
        data_dir: Directory containing .npy files
        categories: List of category names. If None, auto-detects from .npy files
        train_split: Fraction of data to use for training
        batch_size: Batch size
        max_samples_per_category: Maximum samples per category
        num_workers: Number of dataloader workers
        seed: Random seed for reproducibility
        image_size: Size to resize images to (default: 64x64)
    
    Returns:
        train_loader, test_loader, categories
    """
    # Load full dataset
    full_dataset = QuickDrawDataset(
        data_dir=data_dir,
        categories=categories,
        max_samples_per_category=max_samples_per_category,
        image_size=image_size
    )
    
    # Split into train and test
    total_size = len(full_dataset)
    train_size = int(train_split * total_size)
    test_size = total_size - train_size
    
    torch.manual_seed(seed)
    train_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, test_size]
    )
    
    print(f"\nDataset split:")
    print(f"  Train: {len(train_dataset):,} samples")
    print(f"  Test: {len(test_dataset):,} samples")
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader, full_dataset.categories

