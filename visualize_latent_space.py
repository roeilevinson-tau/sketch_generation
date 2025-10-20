"""
Latent Space Visualization for Conditional VAE

This script provides multiple ways to visualize and understand the VAE's latent space:
1. t-SNE/UMAP projection to 2D
2. PCA analysis
3. Linear interpolation between points
4. Latent space grid sampling
5. Category clustering analysis
"""

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import os
from tqdm import tqdm
import argparse
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

from cvae_clip import ConditionalVAE
from quickdraw_dataset import create_quickdraw_dataloaders


def encode_dataset(model, dataloader, clip_embeddings, device, max_samples=5000):
    """
    Encode a dataset to get latent representations
    
    Returns:
        latents: (N, latent_dim) tensor of latent vectors
        labels: (N,) tensor of category labels
        images: (N, 1, 28, 28) tensor of images (optional, for reference)
    """
    model.eval()
    
    all_latents = []
    all_labels = []
    all_images = []
    
    count = 0
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Encoding dataset"):
            if count >= max_samples:
                break
            
            images = images.to(device)
            labels = labels.to(device)
            
            # Get CLIP embeddings for labels
            c = clip_embeddings[labels]
            
            # Encode to latent space
            mu, logvar = model.encode(images, c)
            
            # Use mean (not sampled) for visualization
            all_latents.append(mu.cpu())
            all_labels.append(labels.cpu())
            all_images.append(images.cpu())
            
            count += len(images)
    
    latents = torch.cat(all_latents, dim=0)[:max_samples]
    labels = torch.cat(all_labels, dim=0)[:max_samples]
    images = torch.cat(all_images, dim=0)[:max_samples]
    
    return latents, labels, images


def visualize_tsne(latents, labels, categories, save_path=None):
    """
    Visualize latent space using t-SNE projection to 2D
    """
    print("Computing t-SNE projection...")
    
    # Convert to numpy
    latents_np = latents.numpy()
    labels_np = labels.numpy()
    
    # Apply t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    latents_2d = tsne.fit_transform(latents_np)
    
    # Plot
    plt.figure(figsize=(12, 10))
    
    # Color map
    colors = plt.cm.tab10(np.linspace(0, 1, len(categories)))
    
    for i, category in enumerate(categories):
        mask = labels_np == i
        plt.scatter(
            latents_2d[mask, 0], 
            latents_2d[mask, 1], 
            c=[colors[i]], 
            label=category, 
            alpha=0.6,
            s=50
        )
    
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12)
    plt.title('t-SNE Visualization of Latent Space', fontsize=16)
    plt.xlabel('t-SNE Component 1', fontsize=12)
    plt.ylabel('t-SNE Component 2', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved t-SNE plot to {save_path}')
    else:
        plt.show()
    
    plt.close()
    
    return latents_2d


def visualize_pca(latents, labels, categories, save_path=None):
    """
    Visualize latent space using PCA projection to 2D
    """
    print("Computing PCA projection...")
    
    # Convert to numpy
    latents_np = latents.numpy()
    labels_np = labels.numpy()
    
    # Apply PCA
    pca = PCA(n_components=2)
    latents_2d = pca.fit_transform(latents_np)
    
    # Plot
    plt.figure(figsize=(12, 10))
    
    # Color map
    colors = plt.cm.tab10(np.linspace(0, 1, len(categories)))
    
    for i, category in enumerate(categories):
        mask = labels_np == i
        plt.scatter(
            latents_2d[mask, 0], 
            latents_2d[mask, 1], 
            c=[colors[i]], 
            label=category, 
            alpha=0.6,
            s=50
        )
    
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=12)
    plt.title(f'PCA Visualization of Latent Space\nExplained Variance: {pca.explained_variance_ratio_.sum():.2%}', 
              fontsize=16)
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontsize=12)
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved PCA plot to {save_path}')
    else:
        plt.show()
    
    plt.close()
    
    return latents_2d, pca


def visualize_latent_interpolation(model, clip_embeddings, categories, 
                                   cat_idx1, cat_idx2, num_steps=10, 
                                   num_examples=5, device='cuda', save_path=None):
    """
    Visualize linear interpolation in latent space between two categories
    """
    model.eval()
    
    # Get condition embeddings
    c1 = clip_embeddings[cat_idx1]
    c2 = clip_embeddings[cat_idx2]
    
    # Create interpolation grid
    fig, axes = plt.subplots(num_examples, num_steps, figsize=(num_steps*2, num_examples*2))
    
    with torch.no_grad():
        for example_idx in range(num_examples):
            # Sample two random latent points
            z1 = torch.randn(1, model.latent_dim).to(device)
            z2 = torch.randn(1, model.latent_dim).to(device)
            
            # Interpolate
            for step_idx, alpha in enumerate(np.linspace(0, 1, num_steps)):
                # Interpolate latent
                z_interp = (1 - alpha) * z1 + alpha * z2
                
                # Interpolate condition
                c_interp = ((1 - alpha) * c1 + alpha * c2).unsqueeze(0)
                
                # Generate
                img = model.decode(z_interp, c_interp)
                
                # Plot
                ax = axes[example_idx, step_idx]
                ax.imshow(img.cpu().squeeze(), cmap='gray')
                ax.axis('off')
                
                # Add labels
                if example_idx == 0:
                    if step_idx == 0:
                        ax.set_title(categories[cat_idx1], fontsize=10, fontweight='bold')
                    elif step_idx == num_steps - 1:
                        ax.set_title(categories[cat_idx2], fontsize=10, fontweight='bold')
    
    plt.suptitle(f'Latent Space Interpolation: {categories[cat_idx1]} → {categories[cat_idx2]}', 
                fontsize=16)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved interpolation to {save_path}')
    else:
        plt.show()
    
    plt.close()


def visualize_latent_grid(model, clip_embeddings, category_idx, category_name,
                          grid_size=10, range_std=2.0, device='cuda', save_path=None):
    """
    Sample uniformly from a 2D grid in latent space (using first 2 dimensions)
    """
    model.eval()
    
    # Get condition embedding
    c = clip_embeddings[category_idx:category_idx+1]
    
    # Create grid
    x = np.linspace(-range_std, range_std, grid_size)
    y = np.linspace(-range_std, range_std, grid_size)
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(grid_size*1.5, grid_size*1.5))
    
    with torch.no_grad():
        for i, y_val in enumerate(y):
            for j, x_val in enumerate(x):
                # Create latent vector (vary first 2 dims, rest are 0)
                z = torch.zeros(1, model.latent_dim).to(device)
                z[0, 0] = x_val
                z[0, 1] = y_val
                
                # Generate
                img = model.decode(z, c)
                
                # Plot
                ax = axes[i, j]
                ax.imshow(img.cpu().squeeze(), cmap='gray')
                ax.axis('off')
    
    plt.suptitle(f'Latent Space Grid Sampling: {category_name}\n(First 2 latent dimensions)', 
                fontsize=16)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved grid to {save_path}')
    else:
        plt.show()
    
    plt.close()


def visualize_latent_traversal(model, clip_embeddings, category_idx, category_name,
                               num_dims=10, num_steps=10, range_std=3.0, 
                               device='cuda', save_path=None):
    """
    Traverse individual latent dimensions to understand what each controls
    """
    model.eval()
    
    # Get condition embedding
    c = clip_embeddings[category_idx:category_idx+1]
    
    fig, axes = plt.subplots(num_dims, num_steps, figsize=(num_steps*1.5, num_dims*1.5))
    
    with torch.no_grad():
        for dim in range(num_dims):
            # Start from zero vector
            base_z = torch.zeros(1, model.latent_dim).to(device)
            
            # Traverse this dimension
            values = np.linspace(-range_std, range_std, num_steps)
            for step_idx, val in enumerate(values):
                z = base_z.clone()
                z[0, dim] = val
                
                # Generate
                img = model.decode(z, c)
                
                # Plot
                ax = axes[dim, step_idx]
                ax.imshow(img.cpu().squeeze(), cmap='gray')
                ax.axis('off')
                
                # Label dimension
                if step_idx == 0:
                    ax.text(-0.1, 0.5, f'Dim {dim}', 
                           transform=ax.transAxes, rotation=0,
                           va='center', ha='right', fontsize=10, fontweight='bold')
    
    plt.suptitle(f'Latent Dimension Traversal: {category_name}', fontsize=16)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved traversal to {save_path}')
    else:
        plt.show()
    
    plt.close()


def analyze_latent_statistics(latents, labels, categories):
    """
    Compute and visualize statistics of the latent space
    """
    latents_np = latents.numpy()
    labels_np = labels.numpy()
    
    # Compute statistics per category
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Mean and std per dimension
    ax = axes[0, 0]
    overall_mean = latents_np.mean(axis=0)
    overall_std = latents_np.std(axis=0)
    ax.errorbar(range(len(overall_mean)), overall_mean, yerr=overall_std, fmt='o', alpha=0.6)
    ax.set_xlabel('Latent Dimension')
    ax.set_ylabel('Value')
    ax.set_title('Mean ± Std per Latent Dimension')
    ax.grid(True, alpha=0.3)
    
    # 2. Variance explained by each dimension
    ax = axes[0, 1]
    variances = latents_np.var(axis=0)
    ax.bar(range(len(variances)), variances)
    ax.set_xlabel('Latent Dimension')
    ax.set_ylabel('Variance')
    ax.set_title('Variance per Latent Dimension')
    ax.grid(True, alpha=0.3)
    
    # 3. Distribution of norms
    ax = axes[1, 0]
    norms = np.linalg.norm(latents_np, axis=1)
    ax.hist(norms, bins=50, alpha=0.7, edgecolor='black')
    ax.axvline(norms.mean(), color='red', linestyle='--', label=f'Mean: {norms.mean():.2f}')
    ax.set_xlabel('L2 Norm')
    ax.set_ylabel('Count')
    ax.set_title('Distribution of Latent Vector Norms')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. Inter-category distances
    ax = axes[1, 1]
    category_means = []
    for i in range(len(categories)):
        mask = labels_np == i
        if mask.sum() > 0:
            category_means.append(latents_np[mask].mean(axis=0))
    
    category_means = np.array(category_means)
    
    # Compute pairwise distances
    from scipy.spatial.distance import pdist, squareform
    distances = squareform(pdist(category_means, metric='euclidean'))
    
    im = ax.imshow(distances, cmap='viridis')
    ax.set_xticks(range(len(categories)))
    ax.set_yticks(range(len(categories)))
    ax.set_xticklabels(categories, rotation=45, ha='right')
    ax.set_yticklabels(categories)
    ax.set_title('Inter-Category Distances (Mean Latents)')
    plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    
    return fig


def main():
    parser = argparse.ArgumentParser(description='Visualize VAE latent space')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt',
                       help='Path to model checkpoint')
    parser.add_argument('--data_dir', type=str, default='./data',
                       help='Path to data directory')
    parser.add_argument('--max_samples', type=int, default=5000,
                       help='Maximum samples to encode for t-SNE/PCA')
    parser.add_argument('--batch_size', type=int, default=128,
                       help='Batch size for encoding')
    parser.add_argument('--output_dir', type=str, default='results/latent_space',
                       help='Output directory')
    parser.add_argument('--visualizations', type=str, nargs='+', 
                       default=['tsne', 'pca', 'interpolation', 'grid', 'traversal', 'stats'],
                       choices=['tsne', 'pca', 'interpolation', 'grid', 'traversal', 'stats', 'all'],
                       help='Which visualizations to generate')
    
    args = parser.parse_args()
    
    if 'all' in args.visualizations:
        args.visualizations = ['tsne', 'pca', 'interpolation', 'grid', 'traversal', 'stats']
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load checkpoint
    print(f'\nLoading checkpoint: {args.checkpoint}')
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Get CLIP embeddings and categories
    clip_embeddings = checkpoint['clip_embeddings']
    categories = checkpoint['categories']
    clip_dim = clip_embeddings.shape[1]
    
    print(f'Categories: {categories}')
    
    # Initialize model
    print('Initializing model...')
    model = ConditionalVAE(
        image_channels=1,
        image_size=64,  # Updated to match the new architecture
        latent_dim=128,
        clip_dim=clip_dim
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f'Model loaded successfully')
    print(f'Latent dimension: {model.latent_dim}')
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load data for encoding
    if 'tsne' in args.visualizations or 'pca' in args.visualizations or 'stats' in args.visualizations:
        print(f'\n{"="*80}')
        print('Loading and encoding dataset...')
        print(f'{"="*80}')
        
        _, test_loader, _ = create_quickdraw_dataloaders(
            data_dir=args.data_dir,
            train_split=0.8,
            batch_size=args.batch_size,
            max_samples_per_category=args.max_samples // len(categories),
            num_workers=4
        )
        
        latents, labels, images = encode_dataset(
            model, test_loader, clip_embeddings, device, 
            max_samples=args.max_samples
        )
        
        print(f'Encoded {len(latents)} samples')
    
    # Generate visualizations
    print(f'\n{"="*80}')
    print('Generating Visualizations')
    print(f'{"="*80}')
    
    if 'tsne' in args.visualizations:
        print('\n1. t-SNE Visualization')
        visualize_tsne(
            latents, labels, categories,
            save_path=f'{args.output_dir}/tsne_latent_space.png'
        )
    
    if 'pca' in args.visualizations:
        print('\n2. PCA Visualization')
        visualize_pca(
            latents, labels, categories,
            save_path=f'{args.output_dir}/pca_latent_space.png'
        )
    
    if 'interpolation' in args.visualizations:
        print('\n3. Latent Interpolation')
        # Generate interpolations between a few category pairs
        pairs = [(0, 1), (2, 3), (4, 5)] if len(categories) >= 6 else [(0, 1)]
        for cat1, cat2 in pairs:
            visualize_latent_interpolation(
                model, clip_embeddings, categories, cat1, cat2,
                num_steps=10, num_examples=5, device=device,
                save_path=f'{args.output_dir}/interpolation_{categories[cat1]}_to_{categories[cat2]}.png'
            )
    
    if 'grid' in args.visualizations:
        print('\n4. Latent Grid Sampling')
        # Generate grids for first few categories
        for cat_idx in range(min(3, len(categories))):
            visualize_latent_grid(
                model, clip_embeddings, cat_idx, categories[cat_idx],
                grid_size=10, device=device,
                save_path=f'{args.output_dir}/grid_{categories[cat_idx]}.png'
            )
    
    if 'traversal' in args.visualizations:
        print('\n5. Dimension Traversal')
        # Generate traversals for first few categories
        for cat_idx in range(min(2, len(categories))):
            visualize_latent_traversal(
                model, clip_embeddings, cat_idx, categories[cat_idx],
                num_dims=10, num_steps=10, device=device,
                save_path=f'{args.output_dir}/traversal_{categories[cat_idx]}.png'
            )
    
    if 'stats' in args.visualizations:
        print('\n6. Latent Statistics')
        fig = analyze_latent_statistics(latents, labels, categories)
        fig.savefig(f'{args.output_dir}/latent_statistics.png', dpi=150, bbox_inches='tight')
        print(f'Saved statistics to {args.output_dir}/latent_statistics.png')
        plt.close(fig)
    
    print(f'\n{"="*80}')
    print('Visualization Complete!')
    print(f'{"="*80}')
    print(f'Results saved in: {args.output_dir}/')


if __name__ == '__main__':
    main()



