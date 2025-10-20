"""
Script to generate samples from a trained cVAE model.
This demonstrates how to use the model for inference after training.
"""

import torch
import matplotlib.pyplot as plt
import argparse
import os

from cvae_clip import ConditionalVAE
from clip_embeddings import create_clip_embeddings_cache


def generate_samples_for_category(model, clip_embeddings, category_idx, num_samples=10, device='cuda'):
    """
    Generate samples for a specific category
    """
    model.eval()
    
    # Get CLIP embedding for this category
    c = clip_embeddings[category_idx].unsqueeze(0).repeat(num_samples, 1)
    
    # Generate samples
    samples = model.sample(c, num_samples=num_samples, device=device)
    
    return samples


def visualize_category_samples(samples, category_name, save_path=None):
    """
    Visualize generated samples for a category
    """
    num_samples = len(samples)
    
    fig, axes = plt.subplots(1, num_samples, figsize=(num_samples*2, 2))
    
    for i in range(num_samples):
        if num_samples == 1:
            ax = axes
        else:
            ax = axes[i]
        ax.imshow(samples[i].cpu().squeeze(), cmap='gray')
        ax.axis('off')
    
    plt.suptitle(f'Generated Samples for "{category_name}"', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved to {save_path}')
    else:
        plt.show()
    
    plt.close()


def generate_interpolation(model, clip_embeddings, categories, cat_idx1, cat_idx2, num_steps=10, device='cuda'):
    """
    Generate samples by interpolating between two category conditions
    """
    model.eval()
    
    # Get CLIP embeddings for both categories
    c1 = clip_embeddings[cat_idx1]
    c2 = clip_embeddings[cat_idx2]
    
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


def visualize_interpolation(samples, categories, cat_idx1, cat_idx2, save_path=None):
    """
    Visualize interpolation between two categories
    """
    num_steps = len(samples)
    
    fig, axes = plt.subplots(1, num_steps, figsize=(num_steps*1.5, 2))
    
    for i in range(num_steps):
        ax = axes[i]
        ax.imshow(samples[i].cpu().squeeze(), cmap='gray')
        ax.axis('off')
        
        if i == 0:
            ax.set_title(f'{categories[cat_idx1]}', fontsize=10, fontweight='bold')
        elif i == num_steps - 1:
            ax.set_title(f'{categories[cat_idx2]}', fontsize=10, fontweight='bold')
    
    plt.suptitle(f'Interpolation: {categories[cat_idx1]} → {categories[cat_idx2]}', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved to {save_path}')
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Generate samples from trained cVAE')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt',
                       help='Path to model checkpoint')
    parser.add_argument('--category', type=str, default=None,
                       help='Category name to generate. If not specified, generates for all categories.')
    parser.add_argument('--num_samples', type=int, default=10,
                       help='Number of samples to generate per category')
    parser.add_argument('--interpolate', action='store_true',
                       help='Generate interpolation between categories')
    parser.add_argument('--category1', type=str, default=None,
                       help='First category name for interpolation')
    parser.add_argument('--category2', type=str, default=None,
                       help='Second category name for interpolation')
    parser.add_argument('--num_steps', type=int, default=10,
                       help='Number of interpolation steps')
    parser.add_argument('--output_dir', type=str, default='results/inference',
                       help='Output directory for generated images')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load checkpoint
    print(f'\nLoading checkpoint: {args.checkpoint}')
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Get categories from checkpoint
    if 'categories' in checkpoint:
        categories = checkpoint['categories']
    else:
        # Fallback for old checkpoints (MNIST)
        categories = [str(i) for i in range(10)]
    
    print(f'Categories: {categories}')
    
    # Get CLIP embeddings from checkpoint
    if 'clip_embeddings' in checkpoint and 'texts' in checkpoint:
        clip_embeddings = checkpoint['clip_embeddings']
        texts = checkpoint['texts']
        print(f'Using CLIP embeddings from checkpoint')
    else:
        # Fallback: regenerate CLIP embeddings
        print('Regenerating CLIP embeddings...')
        from clip_embeddings import create_clip_embeddings_cache
        clip_embeddings, texts, _ = create_clip_embeddings_cache(
            device=device, 
            style="descriptive",
            categories=categories,
            dataset_type="quickdraw"
        )
    
    clip_dim = clip_embeddings.shape[1]
    
    # Initialize model
    model = ConditionalVAE(
        image_channels=1,
        image_size=64,  # Updated to match the new architecture
        latent_dim=128,
        clip_dim=clip_dim
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f'Model loaded successfully (trained for {checkpoint["epoch"]} epochs)')
    
    if args.interpolate:
        # Generate interpolation
        if args.category1 is None or args.category2 is None:
            print('Error: --category1 and --category2 must be specified for interpolation')
            print(f'Available categories: {", ".join(categories)}')
            return
        
        if args.category1 not in categories or args.category2 not in categories:
            print(f'Error: Invalid category. Available categories: {", ".join(categories)}')
            return
        
        cat_idx1 = categories.index(args.category1)
        cat_idx2 = categories.index(args.category2)
        
        print(f'\nGenerating interpolation: {args.category1} → {args.category2}')
        samples = generate_interpolation(
            model, clip_embeddings, categories, cat_idx1, cat_idx2, 
            num_steps=args.num_steps, device=device
        )
        save_path = f'{args.output_dir}/interpolation_{args.category1}_to_{args.category2}.png'
        visualize_interpolation(samples, categories, cat_idx1, cat_idx2, save_path=save_path)
    
    elif args.category is not None:
        # Generate for specific category
        if args.category not in categories:
            print(f'Error: Category "{args.category}" not found.')
            print(f'Available categories: {", ".join(categories)}')
            return
        
        cat_idx = categories.index(args.category)
        print(f'\nGenerating {args.num_samples} samples for category "{args.category}"')
        print(f'Condition text: "{texts[cat_idx]}"')
        
        samples = generate_samples_for_category(
            model, clip_embeddings, cat_idx, 
            num_samples=args.num_samples, device=device
        )
        
        save_path = f'{args.output_dir}/{args.category}_samples.png'
        visualize_category_samples(samples, args.category, save_path=save_path)
    
    else:
        # Generate for all categories
        print(f'\nGenerating {args.num_samples} samples for each category')
        
        for cat_idx, category in enumerate(categories):
            print(f'Generating {category}... (condition: "{texts[cat_idx]}")')
            samples = generate_samples_for_category(
                model, clip_embeddings, cat_idx, 
                num_samples=args.num_samples, device=device
            )
            
            save_path = f'{args.output_dir}/{category}_samples.png'
            visualize_category_samples(samples, category, save_path=save_path)
    
    print('\nDone!')


if __name__ == '__main__':
    main()

