"""
Script to compare single-object and two-object generation side-by-side.
This helps visualize the difference between the two models.
"""

import torch
import matplotlib.pyplot as plt
import os
import numpy as np

from cvae_clip import ConditionalVAE
from clip_embeddings import CLIPTextEmbedder


def load_model(checkpoint_path, device='cuda'):
    """
    Load a trained model from checkpoint
    """
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    clip_embeddings = checkpoint['clip_embeddings']
    clip_dim = clip_embeddings.shape[1]
    
    model = ConditionalVAE(
        image_channels=1,
        image_size=64,
        latent_dim=128,
        clip_dim=clip_dim
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, checkpoint


def generate_single_object_samples(model, categories, category, num_samples, device):
    """
    Generate samples for a single object
    """
    # Create CLIP embedding
    embedder = CLIPTextEmbedder(device=device)
    text = f"a sketch of a {category}"
    c = embedder.get_text_embeddings([text])
    c = c.repeat(num_samples, 1)
    
    # Generate
    samples = model.sample(c, num_samples=num_samples, device=device)
    
    return samples, text


def generate_two_object_samples(model, checkpoint, obj1, obj2, num_samples, device):
    """
    Generate samples for two objects
    """
    # Check if the pair exists in checkpoint
    pairs = checkpoint['pairs']
    pair_tuple = tuple(sorted([obj1, obj2]))
    
    if pair_tuple in pairs:
        # Use stored embedding
        pair_idx = pairs.index(pair_tuple)
        clip_embeddings = checkpoint['clip_embeddings']
        c = clip_embeddings[pair_idx].unsqueeze(0).repeat(num_samples, 1)
        text = checkpoint['texts'][pair_idx]
    else:
        # Create new embedding
        embedder = CLIPTextEmbedder(device=device)
        if obj1 == obj2:
            text = f"a sketch of two {obj1}s"
        else:
            text = f"a sketch of a {obj1} and a {obj2}"
        c = embedder.get_text_embeddings([text])
        c = c.repeat(num_samples, 1)
    
    # Generate
    samples = model.sample(c, num_samples=num_samples, device=device)
    
    return samples, text


def create_comparison_figure(single_samples1, single_samples2, two_samples, 
                            obj1, obj2, text1, text2, text_two,
                            save_path='results/comparison_single_vs_two.png'):
    """
    Create a comparison figure showing single-object and two-object generations
    """
    num_samples = len(single_samples1)
    
    fig = plt.figure(figsize=(15, 8))
    
    # Create grid spec for better layout
    gs = fig.add_gridspec(3, num_samples, hspace=0.3, wspace=0.1)
    
    # Row 1: First single object
    for i in range(num_samples):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(single_samples1[i].cpu().squeeze(), cmap='gray')
        ax.axis('off')
        if i == 0:
            ax.text(-0.5, 0.5, f'Single:\n{obj1}', 
                   transform=ax.transAxes, rotation=0,
                   va='center', ha='right', fontsize=10, fontweight='bold')
    
    # Row 2: Second single object
    for i in range(num_samples):
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(single_samples2[i].cpu().squeeze(), cmap='gray')
        ax.axis('off')
        if i == 0:
            ax.text(-0.5, 0.5, f'Single:\n{obj2}', 
                   transform=ax.transAxes, rotation=0,
                   va='center', ha='right', fontsize=10, fontweight='bold')
    
    # Row 3: Two objects combined
    for i in range(num_samples):
        ax = fig.add_subplot(gs[2, i])
        ax.imshow(two_samples[i].cpu().squeeze(), cmap='gray')
        ax.axis('off')
        if i == 0:
            ax.text(-0.5, 0.5, f'Two:\n{obj1}+{obj2}', 
                   transform=ax.transAxes, rotation=0,
                   va='center', ha='right', fontsize=10, fontweight='bold')
    
    # Add title with prompts
    title = f'Comparison: Single-Object vs Two-Object Generation\n'
    title += f'Top: "{text1}" | Middle: "{text2}" | Bottom: "{text_two}"'
    plt.suptitle(title, fontsize=12, y=0.98)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Saved comparison to {save_path}')
    plt.close()


def main():
    """
    Main comparison function
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Paths
    single_checkpoint = 'checkpoints/best_model.pt'
    two_checkpoint = 'checkpoints/best_multi_object_model.pt'
    
    # Check if checkpoints exist
    if not os.path.exists(single_checkpoint):
        print(f"Error: Single-object model not found at {single_checkpoint}")
        print("Please train the single-object model first: python train.py")
        return
    
    if not os.path.exists(two_checkpoint):
        print(f"Error: Two-object model not found at {two_checkpoint}")
        print("Please train the two-object model first: python train_two_object.py")
        return
    
    # Load models
    print("\n" + "="*80)
    print("Loading Models")
    print("="*80)
    single_model, single_checkpoint_data = load_model(single_checkpoint, device)
    two_model, two_checkpoint_data = load_model(two_checkpoint, device)
    
    # Get categories
    single_categories = single_checkpoint_data.get('categories', ['apple', 'car', 'house', 'tree'])
    two_categories = two_checkpoint_data.get('categories', ['apple', 'car', 'house', 'tree'])
    
    print(f"\nSingle-object categories: {', '.join(single_categories)}")
    print(f"Two-object categories: {', '.join(two_categories)}")
    
    # Find common categories
    common = list(set(single_categories) & set(two_categories))
    
    if len(common) < 2:
        print("\nWarning: Not enough common categories between models")
        print("Using available categories...")
        obj1 = single_categories[0] if single_categories else 'apple'
        obj2 = single_categories[1] if len(single_categories) > 1 else obj1
    else:
        obj1, obj2 = common[0], common[1]
    
    print(f"\nGenerating comparison for: {obj1} and {obj2}")
    
    # Generate samples
    print("\n" + "="*80)
    print("Generating Samples")
    print("="*80)
    
    num_samples = 8
    
    print(f"Generating {num_samples} single-object samples for {obj1}...")
    single_samples1, text1 = generate_single_object_samples(
        single_model, single_categories, obj1, num_samples, device
    )
    
    print(f"Generating {num_samples} single-object samples for {obj2}...")
    single_samples2, text2 = generate_single_object_samples(
        single_model, single_categories, obj2, num_samples, device
    )
    
    print(f"Generating {num_samples} two-object samples for {obj1} + {obj2}...")
    two_samples, text_two = generate_two_object_samples(
        two_model, two_checkpoint_data, obj1, obj2, num_samples, device
    )
    
    # Create comparison figure
    print("\n" + "="*80)
    print("Creating Comparison Figure")
    print("="*80)
    create_comparison_figure(
        single_samples1, single_samples2, two_samples,
        obj1, obj2, text1, text2, text_two
    )
    
    # Generate multiple comparisons for different pairs
    print("\nGenerating additional comparisons...")
    
    if len(common) >= 4:
        pairs_to_compare = [
            (common[0], common[1]),
            (common[2], common[3]) if len(common) >= 4 else (common[0], common[2]),
        ]
        
        for i, (o1, o2) in enumerate(pairs_to_compare[1:], start=2):
            print(f"\nComparison {i}: {o1} + {o2}")
            
            s1, t1 = generate_single_object_samples(
                single_model, single_categories, o1, num_samples, device
            )
            s2, t2 = generate_single_object_samples(
                single_model, single_categories, o2, num_samples, device
            )
            ts, tt = generate_two_object_samples(
                two_model, two_checkpoint_data, o1, o2, num_samples, device
            )
            
            create_comparison_figure(
                s1, s2, ts, o1, o2, t1, t2, tt,
                save_path=f'results/comparison_{o1}_{o2}.png'
            )
    
    print("\n" + "="*80)
    print("Comparison Complete!")
    print("="*80)
    print("\nGenerated files:")
    print("  - results/comparison_single_vs_two.png")
    if len(common) >= 4:
        print(f"  - results/comparison_{pairs_to_compare[1][0]}_{pairs_to_compare[1][1]}.png")
    print("\nThese figures show how the two-object model combines concepts")
    print("from individual objects into cohesive multi-object sketches.")


if __name__ == '__main__':
    main()

