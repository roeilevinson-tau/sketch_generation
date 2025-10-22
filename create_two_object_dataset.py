"""
Script to create a synthetic dataset of 64x64 sketches containing 2 objects.
Each sketch will contain two objects positioned side-by-side or with overlap.
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from itertools import combinations_with_replacement, product
import random
from tqdm import tqdm
import matplotlib.pyplot as plt


def load_single_object_data(data_dir='./data', categories=None, max_samples_per_category=1000):
    """
    Load single object sketches from .npy files
    
    Args:
        data_dir: Directory containing .npy files
        categories: List of category names. If None, loads all categories
        max_samples_per_category: Maximum samples to load per category
    
    Returns:
        data_dict: Dictionary mapping category name to array of sketches
        categories: List of category names
    """
    if categories is None:
        categories = [f.replace('.npy', '') for f in os.listdir(data_dir) 
                     if f.endswith('.npy')]
        categories.sort()
    
    print(f"Loading single object data from {data_dir}")
    print(f"Categories: {', '.join(categories)}")
    
    data_dict = {}
    for category in categories:
        filepath = os.path.join(data_dir, f"{category}.npy")
        if not os.path.exists(filepath):
            print(f"Warning: {filepath} not found, skipping...")
            continue
        
        # Load and limit samples
        category_data = np.load(filepath)
        if max_samples_per_category is not None:
            category_data = category_data[:max_samples_per_category]
        
        # Reshape to 28x28 and normalize
        category_data = category_data.reshape(-1, 28, 28).astype(np.float32) / 255.0
        data_dict[category] = category_data
        
        print(f"  {category}: {len(category_data)} samples")
    
    return data_dict, sorted(data_dict.keys())


def upscale_to_64x64(image):
    """
    Upscale a 28x28 image to 64x64 using bilinear interpolation
    
    Args:
        image: numpy array of shape (28, 28)
    
    Returns:
        upscaled: numpy array of shape (64, 64)
    """
    # Convert to torch tensor
    image_tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)  # (1, 1, 28, 28)
    
    # Upscale
    upscaled = F.interpolate(
        image_tensor, 
        size=(64, 64), 
        mode='bilinear', 
        align_corners=False
    )
    
    # Convert back to numpy
    return upscaled.squeeze().numpy()


def create_two_object_sketch(obj1, obj2, image_size=64, layout='side_by_side', random_position=False):
    """
    Combine two 28x28 objects into a single 64x64 sketch
    
    Args:
        obj1: First object (28x28 numpy array)
        obj2: Second object (28x28 numpy array)
        image_size: Output image size (default: 64)
        layout: Layout strategy ('side_by_side', 'random', 'overlap')
        random_position: If True, add random jitter to positions
    
    Returns:
        combined: Combined sketch (64x64 numpy array)
    """
    canvas = np.zeros((image_size, image_size), dtype=np.float32)
    
    if layout == 'side_by_side':
        # Place objects side by side with some spacing
        spacing = 4
        total_width = 28 * 2 + spacing
        start_x = (image_size - total_width) // 2
        start_y = (image_size - 28) // 2
        
        if random_position:
            # Add small random jitter
            jitter_x = random.randint(-4, 4)
            jitter_y = random.randint(-4, 4)
            start_x = max(0, min(image_size - total_width, start_x + jitter_x))
            start_y = max(0, min(image_size - 28, start_y + jitter_y))
        
        # Place first object
        canvas[start_y:start_y+28, start_x:start_x+28] = np.maximum(
            canvas[start_y:start_y+28, start_x:start_x+28], obj1
        )
        
        # Place second object
        canvas[start_y:start_y+28, start_x+28+spacing:start_x+28+spacing+28] = np.maximum(
            canvas[start_y:start_y+28, start_x+28+spacing:start_x+28+spacing+28], obj2
        )
    
    elif layout == 'random':
        # Place objects at random non-overlapping positions
        # First object
        x1 = random.randint(0, image_size - 28)
        y1 = random.randint(0, image_size - 28)
        canvas[y1:y1+28, x1:x1+28] = np.maximum(canvas[y1:y1+28, x1:x1+28], obj1)
        
        # Second object - try to avoid complete overlap
        attempts = 0
        max_attempts = 10
        while attempts < max_attempts:
            x2 = random.randint(0, image_size - 28)
            y2 = random.randint(0, image_size - 28)
            # Check if not too much overlap
            if abs(x1 - x2) > 14 or abs(y1 - y2) > 14:
                break
            attempts += 1
        
        canvas[y2:y2+28, x2:x2+28] = np.maximum(canvas[y2:y2+28, x2:x2+28], obj2)
    
    elif layout == 'overlap':
        # Place objects with some overlap in the center
        center = image_size // 2
        offset = random.randint(8, 16)
        
        # First object (slightly left)
        x1 = center - 14 - offset // 2
        y1 = center - 14
        canvas[y1:y1+28, x1:x1+28] = np.maximum(canvas[y1:y1+28, x1:x1+28], obj1)
        
        # Second object (slightly right)
        x2 = center - 14 + offset // 2
        y2 = center - 14
        canvas[y2:y2+28, x2:x2+28] = np.maximum(canvas[y2:y2+28, x2:x2+28], obj2)
    
    else:
        raise ValueError(f"Unknown layout: {layout}")
    
    # Clip values to [0, 1]
    canvas = np.clip(canvas, 0, 1)
    
    return canvas


def generate_two_object_dataset(
    data_dict,
    categories,
    num_samples_per_pair=500,
    image_size=64,
    output_dir='./data_two_objects',
    layout='side_by_side',
    random_position=True,
    seed=42
):
    """
    Generate a dataset of two-object sketches
    
    Args:
        data_dict: Dictionary mapping category to array of sketches
        categories: List of category names
        num_samples_per_pair: Number of samples to generate per object pair
        image_size: Output image size (default: 64)
        output_dir: Directory to save the dataset
        layout: Layout strategy for combining objects
        random_position: Whether to add random jitter to positions
        seed: Random seed for reproducibility
    
    Returns:
        dataset: numpy array of shape (num_samples, image_size, image_size)
        labels: list of tuples (category1, category2)
        label_to_idx: dictionary mapping (cat1, cat2) to integer label
    """
    random.seed(seed)
    np.random.seed(seed)
    
    # Create all pairs (including same object twice)
    pairs = list(combinations_with_replacement(categories, 2))
    print(f"\nGenerating {len(pairs)} object pairs")
    print(f"Samples per pair: {num_samples_per_pair}")
    print(f"Total samples: {len(pairs) * num_samples_per_pair:,}")
    
    all_sketches = []
    all_labels = []
    
    for cat1, cat2 in tqdm(pairs, desc="Generating pairs"):
        obj1_data = data_dict[cat1]
        obj2_data = data_dict[cat2]
        
        for _ in range(num_samples_per_pair):
            # Randomly sample objects
            obj1 = obj1_data[random.randint(0, len(obj1_data) - 1)]
            obj2 = obj2_data[random.randint(0, len(obj2_data) - 1)]
            
            # Combine objects
            combined = create_two_object_sketch(
                obj1, obj2, 
                image_size=image_size, 
                layout=layout, 
                random_position=random_position
            )
            
            all_sketches.append(combined)
            all_labels.append((cat1, cat2))
    
    # Convert to numpy arrays
    dataset = np.array(all_sketches, dtype=np.float32)
    
    # Create label to index mapping
    unique_labels = sorted(list(set(all_labels)))
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    label_indices = np.array([label_to_idx[label] for label in all_labels], dtype=np.int64)
    
    # Save dataset
    os.makedirs(output_dir, exist_ok=True)
    
    np.save(os.path.join(output_dir, 'sketches.npy'), dataset)
    np.save(os.path.join(output_dir, 'label_indices.npy'), label_indices)
    
    # Save metadata
    import json
    metadata = {
        'num_samples': len(dataset),
        'image_size': image_size,
        'categories': categories,
        'pairs': [(cat1, cat2) for cat1, cat2 in unique_labels],
        'label_to_idx': {f"{cat1}__{cat2}": idx for (cat1, cat2), idx in label_to_idx.items()},
        'layout': layout,
        'random_position': random_position,
        'seed': seed
    }
    
    with open(os.path.join(output_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nDataset saved to {output_dir}")
    print(f"  - sketches.npy: {dataset.shape}")
    print(f"  - label_indices.npy: {label_indices.shape}")
    print(f"  - metadata.json")
    
    return dataset, all_labels, label_to_idx


def visualize_samples(dataset, labels, label_to_idx, num_samples=10, save_path='data_two_objects/samples.png'):
    """
    Visualize random samples from the dataset
    """
    indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
    
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.flatten()
    
    for i, idx in enumerate(indices):
        sketch = dataset[idx]
        label = labels[idx]
        
        axes[i].imshow(sketch, cmap='gray')
        axes[i].axis('off')
        axes[i].set_title(f"{label[0]} + {label[1]}", fontsize=10)
    
    plt.suptitle('Sample Two-Object Sketches', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved sample visualization to {save_path}")
    plt.close()


def main():
    # Configuration
    data_dir = './data'
    output_dir = './data_two_objects'
    
    # Use all available categories or specify subset
    categories = ['apple', 'car', 'carrot', 'clock', 'cloud', 
                  'fish', 'house', 'rabbit', 'star', 'tree']
    
    # Dataset parameters
    max_samples_per_category = 1000  # Limit single-object samples to load
    num_samples_per_pair = 500  # Number of combined sketches per pair
    image_size = 64
    layout = 'side_by_side'  # Options: 'side_by_side', 'random', 'overlap'
    random_position = True
    seed = 42
    
    print("="*80)
    print("Creating Two-Object Sketch Dataset")
    print("="*80)
    
    # Load single-object data
    data_dict, categories = load_single_object_data(
        data_dir=data_dir,
        categories=categories,
        max_samples_per_category=max_samples_per_category
    )
    
    # Generate two-object dataset
    dataset, labels, label_to_idx = generate_two_object_dataset(
        data_dict=data_dict,
        categories=categories,
        num_samples_per_pair=num_samples_per_pair,
        image_size=image_size,
        output_dir=output_dir,
        layout=layout,
        random_position=random_position,
        seed=seed
    )
    
    # Visualize samples
    visualize_samples(dataset, labels, label_to_idx, 
                     save_path=os.path.join(output_dir, 'samples.png'))
    
    print("\n" + "="*80)
    print("Dataset Creation Complete!")
    print("="*80)
    print(f"\nDataset statistics:")
    print(f"  - Total samples: {len(dataset):,}")
    print(f"  - Image size: {image_size}x{image_size}")
    print(f"  - Number of unique pairs: {len(label_to_idx)}")
    print(f"  - Categories: {', '.join(categories)}")
    print(f"  - Layout: {layout}")
    print(f"\nYou can now train the model using: python train_two_object.py")


if __name__ == '__main__':
    main()

