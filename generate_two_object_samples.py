"""
Script to generate two-object sketch samples from a trained cVAE model.
"""

import torch
import matplotlib.pyplot as plt
import argparse
import os
import numpy as np

from cvae_clip import ConditionalVAE
from clip_embeddings import CLIPTextEmbedder


def load_model_and_metadata(checkpoint_path, device='cuda'):
    """
    Load trained model and metadata from checkpoint
    
    Returns:
        model, clip_embeddings, texts, pairs, categories, metadata
    """
    print(f'Loading checkpoint: {checkpoint_path}')
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get metadata
    clip_embeddings = checkpoint['clip_embeddings']
    texts = checkpoint['texts']
    pairs = checkpoint['pairs']
    categories = checkpoint['categories']
    metadata = checkpoint.get('metadata', {})
    
    clip_dim = clip_embeddings.shape[1]
    
    # Initialize model
    model = ConditionalVAE(
        image_channels=1,
        image_size=64,
        latent_dim=128,
        clip_dim=clip_dim
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f'Model loaded successfully (trained for {checkpoint["epoch"]} epochs)')
    print(f'Number of object pairs: {len(pairs)}')
    
    return model, clip_embeddings, texts, pairs, categories, metadata


def generate_samples_for_pair(model, clip_embeddings, pair_idx, num_samples=10, device='cuda'):
    """
    Generate samples for a specific object pair
    """
    model.eval()
    
    # Get CLIP embedding for this pair
    c = clip_embeddings[pair_idx].unsqueeze(0).repeat(num_samples, 1)
    
    # Generate samples
    samples = model.sample(c, num_samples=num_samples, device=device)
    
    return samples


def visualize_pair_samples(samples, pair_label, text_prompt, save_path=None):
    """
    Visualize generated samples for an object pair
    """
    num_samples = len(samples)
    
    cols = min(5, num_samples)
    rows = (num_samples + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols*2, rows*2))
    
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)
    
    for i in range(num_samples):
        row = i // cols
        col = i % cols
        ax = axes[row, col]
        ax.imshow(samples[i].cpu().squeeze(), cmap='gray')
        ax.axis('off')
    
    # Hide unused subplots
    for i in range(num_samples, rows * cols):
        row = i // cols
        col = i % cols
        axes[row, col].axis('off')
    
    plt.suptitle(f'Generated Samples: {pair_label}\n"{text_prompt}"', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved to {save_path}')
    else:
        plt.show()
    
    plt.close()


def generate_grid_for_all_pairs(model, clip_embeddings, pairs, texts, 
                                num_samples_per_pair=6, save_path=None):
    """
    Generate a grid showing samples for all object pairs
    """
    model.eval()
    
    num_pairs = len(pairs)
    
    # Generate samples for each pair
    all_samples = []
    for pair_idx in range(num_pairs):
        samples = generate_samples_for_pair(
            model, clip_embeddings, pair_idx, 
            num_samples=num_samples_per_pair, 
            device=clip_embeddings.device
        )
        all_samples.append(samples)
    
    # Create grid
    fig, axes = plt.subplots(num_pairs, num_samples_per_pair, 
                            figsize=(num_samples_per_pair*1.5, num_pairs*1.5))
    
    if num_pairs == 1:
        axes = axes.reshape(1, -1)
    
    for pair_idx in range(num_pairs):
        cat1, cat2 = pairs[pair_idx]
        pair_label = f"{cat1}+{cat2}"
        
        for sample_idx in range(num_samples_per_pair):
            ax = axes[pair_idx, sample_idx]
            ax.imshow(all_samples[pair_idx][sample_idx].cpu().squeeze(), cmap='gray')
            ax.axis('off')
            
            if sample_idx == 0:
                ax.text(-0.5, 0.5, pair_label, 
                       transform=ax.transAxes, rotation=90, 
                       va='center', ha='right', fontsize=8, fontweight='bold')
    
    plt.suptitle('Generated Two-Object Sketches - All Pairs', fontsize=14, y=0.995)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved grid to {save_path}')
    else:
        plt.show()
    
    plt.close()


def generate_custom_pair(model, categories, obj1, obj2, num_samples=10, device='cuda'):
    """
    Generate samples for a custom object pair by creating CLIP embedding on-the-fly
    """
    model.eval()
    
    # Create text prompt
    if obj1 == obj2:
        text = f"a sketch of two {obj1}s"
    else:
        text = f"a sketch of a {obj1} and a {obj2}"
    
    print(f"Generating samples for: {text}")
    
    # Get CLIP embedding
    embedder = CLIPTextEmbedder(device=device)
    c = embedder.get_text_embeddings([text])
    c = c.repeat(num_samples, 1)
    
    # Generate samples
    samples = model.sample(c, num_samples=num_samples, device=device)
    
    return samples, text


def interpolate_between_pairs(model, clip_embeddings, pairs, pair_idx1, pair_idx2, 
                             num_steps=10, device='cuda'):
    """
    Generate samples by interpolating between two object pair conditions
    """
    model.eval()
    
    # Get CLIP embeddings for both pairs
    c1 = clip_embeddings[pair_idx1]
    c2 = clip_embeddings[pair_idx2]
    
    # Sample a single latent vector
    z = torch.randn(1, model.latent_dim).to(device)
    
    # Interpolate between the two CLIP embeddings
    alphas = torch.linspace(0, 1, num_steps).to(device)
    samples = []
    
    with torch.no_grad():
        for alpha in alphas:
            # Linear interpolation
            c_interp = (1 - alpha) * c1 + alpha * c2
            c_interp = c_interp.unsqueeze(0)
            
            # Generate sample
            sample = model.decode(z, c_interp)
            samples.append(sample)
    
    samples = torch.cat(samples, dim=0)
    
    return samples


def visualize_interpolation(samples, pairs, pair_idx1, pair_idx2, save_path=None):
    """
    Visualize interpolation between two object pairs
    """
    num_steps = len(samples)
    
    cat1_1, cat1_2 = pairs[pair_idx1]
    cat2_1, cat2_2 = pairs[pair_idx2]
    label1 = f"{cat1_1}+{cat1_2}"
    label2 = f"{cat2_1}+{cat2_2}"
    
    fig, axes = plt.subplots(1, num_steps, figsize=(num_steps*1.5, 2))
    
    for i in range(num_steps):
        ax = axes[i]
        ax.imshow(samples[i].cpu().squeeze(), cmap='gray')
        ax.axis('off')
        
        if i == 0:
            ax.set_title(label1, fontsize=10, fontweight='bold')
        elif i == num_steps - 1:
            ax.set_title(label2, fontsize=10, fontweight='bold')
    
    plt.suptitle(f'Interpolation: {label1} → {label2}', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved to {save_path}')
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Generate two-object sketch samples')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_multi_object_model.pt',
                       help='Path to model checkpoint')
    parser.add_argument('--pair', type=str, nargs=2, default=None,
                       help='Generate for specific pair (e.g., --pair apple car)')
    parser.add_argument('--num_samples', type=int, default=10,
                       help='Number of samples to generate')
    parser.add_argument('--all_pairs', action='store_true',
                       help='Generate grid for all pairs')
    parser.add_argument('--interpolate', action='store_true',
                       help='Generate interpolation between pairs')
    parser.add_argument('--pair1', type=str, nargs=2, default=None,
                       help='First pair for interpolation (e.g., --pair1 apple car)')
    parser.add_argument('--pair2', type=str, nargs=2, default=None,
                       help='Second pair for interpolation (e.g., --pair2 house tree)')
    parser.add_argument('--num_steps', type=int, default=10,
                       help='Number of interpolation steps')
    parser.add_argument('--output_dir', type=str, default='results/two_object_inference',
                       help='Output directory for generated images')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load model and metadata
    model, clip_embeddings, texts, pairs, categories, metadata = load_model_and_metadata(
        args.checkpoint, device
    )
    
    print(f'\nAvailable categories: {", ".join(categories)}')
    print(f'\nNumber of pairs: {len(pairs)}')
    print('\nExample pairs:')
    for i, (cat1, cat2) in enumerate(pairs[:10]):
        print(f"  {i}: {cat1} + {cat2}")
    if len(pairs) > 10:
        print(f"  ... and {len(pairs) - 10} more")
    
    if args.all_pairs:
        # Generate grid for all pairs
        print('\nGenerating grid for all pairs...')
        generate_grid_for_all_pairs(
            model, clip_embeddings, pairs, texts,
            num_samples_per_pair=6,
            save_path=f'{args.output_dir}/all_pairs_grid.png'
        )
    
    elif args.interpolate:
        # Generate interpolation
        if args.pair1 is None or args.pair2 is None:
            print('Error: --pair1 and --pair2 must be specified for interpolation')
            print(f'Example: --pair1 apple car --pair2 house tree')
            return
        
        # Find pair indices
        pair1_tuple = tuple(sorted(args.pair1))
        pair2_tuple = tuple(sorted(args.pair2))
        
        try:
            pair_idx1 = pairs.index(pair1_tuple)
        except ValueError:
            print(f'Error: Pair {args.pair1} not found in dataset')
            return
        
        try:
            pair_idx2 = pairs.index(pair2_tuple)
        except ValueError:
            print(f'Error: Pair {args.pair2} not found in dataset')
            return
        
        print(f'\nGenerating interpolation: {pair1_tuple} → {pair2_tuple}')
        samples = interpolate_between_pairs(
            model, clip_embeddings, pairs, pair_idx1, pair_idx2,
            num_steps=args.num_steps, device=device
        )
        
        save_path = f'{args.output_dir}/interpolation_{args.pair1[0]}_{args.pair1[1]}_to_{args.pair2[0]}_{args.pair2[1]}.png'
        visualize_interpolation(samples, pairs, pair_idx1, pair_idx2, save_path=save_path)
    
    elif args.pair is not None:
        # Generate for specific pair
        obj1, obj2 = args.pair
        
        if obj1 not in categories or obj2 not in categories:
            print(f'Error: Invalid category. Available: {", ".join(categories)}')
            return
        
        # Check if this pair exists in the dataset
        pair_tuple = tuple(sorted([obj1, obj2]))
        if pair_tuple in pairs:
            pair_idx = pairs.index(pair_tuple)
            text_prompt = texts[pair_idx]
            print(f'\nGenerating {args.num_samples} samples for pair: {obj1} + {obj2}')
            print(f'Text prompt: "{text_prompt}"')
            
            samples = generate_samples_for_pair(
                model, clip_embeddings, pair_idx,
                num_samples=args.num_samples, device=device
            )
        else:
            # Generate using custom CLIP embedding
            print(f'\nPair {obj1} + {obj2} not in training set, using custom CLIP embedding')
            samples, text_prompt = generate_custom_pair(
                model, categories, obj1, obj2,
                num_samples=args.num_samples, device=device
            )
        
        pair_label = f"{obj1}+{obj2}"
        save_path = f'{args.output_dir}/{pair_label}_samples.png'
        visualize_pair_samples(samples, pair_label, text_prompt, save_path=save_path)
    
    else:
        # Generate samples for random pairs
        print(f'\nGenerating samples for random pairs...')
        num_pairs_to_show = min(10, len(pairs))
        random_indices = np.random.choice(len(pairs), num_pairs_to_show, replace=False)
        
        for idx in random_indices:
            cat1, cat2 = pairs[idx]
            pair_label = f"{cat1}+{cat2}"
            text_prompt = texts[idx]
            
            print(f'Generating {pair_label}...')
            samples = generate_samples_for_pair(
                model, clip_embeddings, idx,
                num_samples=args.num_samples, device=device
            )
            
            save_path = f'{args.output_dir}/{pair_label}_samples.png'
            visualize_pair_samples(samples, pair_label, text_prompt, save_path=save_path)
    
    print('\nDone!')


if __name__ == '__main__':
    main()

