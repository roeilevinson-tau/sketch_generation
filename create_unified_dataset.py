"""
Script to create a unified dataset containing BOTH single-object and two-object sketches.
This allows training a single model that can generate both types of sketches.
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from itertools import combinations_with_replacement
import random
from tqdm import tqdm
import matplotlib.pyplot as plt
import json


def load_single_object_data(data_dir='./data', categories=None, max_samples_per_category=2000):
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
    image_tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)  # (1, 1, 28, 28)
    upscaled = F.interpolate(
        image_tensor, 
        size=(64, 64), 
        mode='bilinear', 
        align_corners=False
    )
    return upscaled.squeeze().numpy()


def create_single_object_sketch(obj, image_size=64):
    """
    Place a single 28x28 object centered in a 64x64 canvas
    
    Args:
        obj: Object (28x28 numpy array)
        image_size: Output image size (default: 64)
    
    Returns:
        sketch: Single object sketch (64x64 numpy array)
    """
    canvas = np.zeros((image_size, image_size), dtype=np.float32)
    
    # Center the object
    start_x = (image_size - 28) // 2
    start_y = (image_size - 28) // 2
    
    canvas[start_y:start_y+28, start_x:start_x+28] = obj
    
    return canvas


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
        spacing = 4
        total_width = 28 * 2 + spacing
        start_x = (image_size - total_width) // 2
        start_y = (image_size - 28) // 2
        
        if random_position:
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
        # First object
        x1 = random.randint(0, image_size - 28)
        y1 = random.randint(0, image_size - 28)
        canvas[y1:y1+28, x1:x1+28] = np.maximum(canvas[y1:y1+28, x1:x1+28], obj1)
        
        # Second object - avoid too much overlap
        attempts = 0
        max_attempts = 10
        while attempts < max_attempts:
            x2 = random.randint(0, image_size - 28)
            y2 = random.randint(0, image_size - 28)
            if abs(x1 - x2) > 14 or abs(y1 - y2) > 14:
                break
            attempts += 1
        
        canvas[y2:y2+28, x2:x2+28] = np.maximum(canvas[y2:y2+28, x2:x2+28], obj2)
    
    elif layout == 'overlap':
        center = image_size // 2
        offset = random.randint(8, 16)
        
        x1 = center - 14 - offset // 2
        y1 = center - 14
        canvas[y1:y1+28, x1:x1+28] = np.maximum(canvas[y1:y1+28, x1:x1+28], obj1)
        
        x2 = center - 14 + offset // 2
        y2 = center - 14
        canvas[y2:y2+28, x2:x2+28] = np.maximum(canvas[y2:y2+28, x2:x2+28], obj2)
    
    canvas = np.clip(canvas, 0, 1)
    return canvas


def generate_unified_dataset(
    data_dict,
    categories,
    num_single_samples=1000,
    num_two_samples=500,
    image_size=64,
    output_dir='./data_unified',
    layout='side_by_side',
    random_position=True,
    seed=42
):
    """
    Generate a unified dataset containing both single and two-object sketches
    
    Args:
        data_dict: Dictionary mapping category to array of sketches
        categories: List of category names
        num_single_samples: Number of single-object samples per category
        num_two_samples: Number of two-object samples per pair
        image_size: Output image size (default: 64)
        output_dir: Directory to save the dataset
        layout: Layout strategy for combining objects
        random_position: Whether to add random jitter to positions
        seed: Random seed for reproducibility
    
    Returns:
        dataset: numpy array of all sketches
        labels: list of labels (category name for single, tuple for pairs)
        label_to_idx: dictionary mapping labels to indices
        sketch_types: list indicating type (0=single, 1=two-object)
    """
    random.seed(seed)
    np.random.seed(seed)
    
    all_sketches = []
    all_labels = []
    all_types = []  # 0 for single, 1 for two objects
    
    # Generate single-object samples
    print(f"\nGenerating single-object samples...")
    print(f"Categories: {len(categories)}")
    print(f"Samples per category: {num_single_samples}")
    
    for cat in tqdm(categories, desc="Single objects"):
        cat_data = data_dict[cat]
        
        for _ in range(num_single_samples):
            # Randomly sample an object
            obj = cat_data[random.randint(0, len(cat_data) - 1)]
            
            # Create single-object sketch (centered)
            sketch = create_single_object_sketch(obj, image_size=image_size)
            
            all_sketches.append(sketch)
            all_labels.append(cat)  # Single category name
            all_types.append(0)  # Single object type
    
    # Generate two-object samples
    pairs = list(combinations_with_replacement(categories, 2))
    print(f"\nGenerating two-object samples...")
    print(f"Object pairs: {len(pairs)}")
    print(f"Samples per pair: {num_two_samples}")
    
    for cat1, cat2 in tqdm(pairs, desc="Object pairs"):
        obj1_data = data_dict[cat1]
        obj2_data = data_dict[cat2]
        
        for _ in range(num_two_samples):
            # Randomly sample objects
            obj1 = obj1_data[random.randint(0, len(obj1_data) - 1)]
            obj2 = obj2_data[random.randint(0, len(obj2_data) - 1)]
            
            # Combine objects
            sketch = create_two_object_sketch(
                obj1, obj2, 
                image_size=image_size, 
                layout=layout, 
                random_position=random_position
            )
            
            all_sketches.append(sketch)
            all_labels.append((cat1, cat2))  # Tuple for pairs
            all_types.append(1)  # Two-object type
    
    # Convert to numpy arrays
    dataset = np.array(all_sketches, dtype=np.float32)
    sketch_types = np.array(all_types, dtype=np.int8)
    
    # Create unified label to index mapping
    # Single objects: "cat" -> idx
    # Two objects: "cat1__cat2" -> idx
    unique_labels = []
    for label in all_labels:
        if isinstance(label, tuple):
            unique_labels.append(f"{label[0]}__{label[1]}")
        else:
            unique_labels.append(label)
    
    unique_label_set = sorted(list(set(unique_labels)))
    label_to_idx = {label: idx for idx, label in enumerate(unique_label_set)}
    
    # Map all labels to indices
    label_indices = np.array([label_to_idx[ul] for ul in unique_labels], dtype=np.int64)
    
    # Save dataset
    os.makedirs(output_dir, exist_ok=True)
    
    np.save(os.path.join(output_dir, 'sketches.npy'), dataset)
    np.save(os.path.join(output_dir, 'label_indices.npy'), label_indices)
    np.save(os.path.join(output_dir, 'sketch_types.npy'), sketch_types)
    
    # Save metadata
    metadata = {
        'num_samples': len(dataset),
        'num_single_samples': int(np.sum(sketch_types == 0)),
        'num_two_samples': int(np.sum(sketch_types == 1)),
        'image_size': image_size,
        'categories': categories,
        'single_categories': categories,
        'two_object_pairs': [(cat1, cat2) for cat1, cat2 in pairs],
        'label_to_idx': label_to_idx,
        'layout': layout,
        'random_position': random_position,
        'seed': seed,
        'num_single_per_category': num_single_samples,
        'num_two_per_pair': num_two_samples
    }
    
    with open(os.path.join(output_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nDataset saved to {output_dir}")
    print(f"  - sketches.npy: {dataset.shape}")
    print(f"  - label_indices.npy: {label_indices.shape}")
    print(f"  - sketch_types.npy: {sketch_types.shape}")
    print(f"  - metadata.json")
    print(f"\nDataset statistics:")
    print(f"  - Single-object samples: {np.sum(sketch_types == 0):,}")
    print(f"  - Two-object samples: {np.sum(sketch_types == 1):,}")
    print(f"  - Total samples: {len(dataset):,}")
    print(f"  - Number of unique labels: {len(label_to_idx)}")
    
    return dataset, all_labels, label_to_idx, sketch_types


def visualize_samples(dataset, labels, sketch_types, num_samples=20, save_path='data_unified/samples.png'):
    """
    Visualize random samples from the unified dataset
    Shows both single and two-object sketches
    """
    # Get indices for single and two-object samples
    single_indices = np.where(sketch_types == 0)[0]
    two_indices = np.where(sketch_types == 1)[0]
    
    # Sample from each type
    n_single = min(10, len(single_indices))
    n_two = min(10, len(two_indices))
    
    single_samples = random.sample(list(single_indices), n_single)
    two_samples = random.sample(list(two_indices), n_two)
    
    fig, axes = plt.subplots(2, 10, figsize=(20, 4))
    
    # Plot single-object samples
    for i in range(10):
        ax = axes[0, i]
        if i < n_single:
            idx = single_samples[i]
            sketch = dataset[idx]
            label = labels[idx]
            
            ax.imshow(sketch, cmap='gray')
            ax.set_title(f"{label}", fontsize=9)
        ax.axis('off')
    
    axes[0, 0].text(-0.5, 0.5, 'Single\nObjects', 
                   transform=axes[0, 0].transAxes, rotation=0,
                   va='center', ha='right', fontsize=11, fontweight='bold')
    
    # Plot two-object samples
    for i in range(10):
        ax = axes[1, i]
        if i < n_two:
            idx = two_samples[i]
            sketch = dataset[idx]
            label = labels[idx]
            
            ax.imshow(sketch, cmap='gray')
            if isinstance(label, tuple):
                ax.set_title(f"{label[0]}+{label[1]}", fontsize=9)
            else:
                ax.set_title(f"{label}", fontsize=9)
        ax.axis('off')
    
    axes[1, 0].text(-0.5, 0.5, 'Two\nObjects', 
                   transform=axes[1, 0].transAxes, rotation=0,
                   va='center', ha='right', fontsize=11, fontweight='bold')
    
    plt.suptitle('Unified Dataset: Single & Two-Object Sketches', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved sample visualization to {save_path}")
    plt.close()


def main():
    # Configuration
    data_dir = './data'
    output_dir = './data_unified'
    
    # Use all available categories or specify subset
    categories = ['apple', 'car', 'carrot', 'clock', 'cloud', 
                  'fish', 'house', 'rabbit', 'star', 'tree']
    
    # Dataset parameters
    max_samples_per_category = 20000  # Source samples to load
    num_single_samples = 5000  # Single-object samples per category
    num_two_samples = 3000  # Two-object samples per pair
    image_size = 64
    layout = 'side_by_side'
    random_position = True
    seed = 42
    
    print("="*80)
    print("Creating Unified Dataset (Single + Two-Object Sketches)")
    print("="*80)
    
    # Load single-object data
    data_dict, categories = load_single_object_data(
        data_dir=data_dir,
        categories=categories,
        max_samples_per_category=max_samples_per_category
    )
    
    # Generate unified dataset
    dataset, labels, label_to_idx, sketch_types = generate_unified_dataset(
        data_dict=data_dict,
        categories=categories,
        num_single_samples=num_single_samples,
        num_two_samples=num_two_samples,
        image_size=image_size,
        output_dir=output_dir,
        layout=layout,
        random_position=random_position,
        seed=seed
    )
    
    # Visualize samples
    visualize_samples(dataset, labels, sketch_types, 
                     save_path=os.path.join(output_dir, 'samples.png'))
    
    print("\n" + "="*80)
    print("Dataset Creation Complete!")
    print("="*80)
    print(f"\nDataset statistics:")
    print(f"  - Total samples: {len(dataset):,}")
    print(f"  - Single-object samples: {np.sum(sketch_types == 0):,}")
    print(f"  - Two-object samples: {np.sum(sketch_types == 1):,}")
    print(f"  - Image size: {image_size}x{image_size}")
    print(f"  - Categories: {', '.join(categories)}")
    print(f"  - Layout: {layout}")
    print(f"\nYou can now train the unified model using: python train_unified.py")


if __name__ == '__main__':
    main()

