"""
CLIP-Guided Latent Space Navigation

This script optimizes latent vectors to generate images that better match
target CLIP text embeddings. Instead of randomly sampling z, we use gradient
descent to find latent codes that produce images closer to the text description.

This allows "navigating" the latent space guided by CLIP's semantic understanding.
"""

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import os
from tqdm import tqdm
import argparse

from cvae_clip import ConditionalVAE
from clip_embeddings import CLIPTextEmbedder


def clip_guided_latent_optimization(
    model,
    clip_embedder,
    target_text,
    condition_embedding,
    device='cuda',
    num_iterations=500,
    learning_rate=0.05,
    initial_noise_scale=1.0,
    temperature=1.0,
    save_trajectory=False
):
    """
    Optimize a latent vector to generate an image matching the target text.
    
    Args:
        model: Trained cVAE model
        clip_embedder: CLIP embedder for image and text
        target_text: Target text description (e.g., "A sketch of a house")
        condition_embedding: CLIP embedding for conditioning the cVAE
        device: Device to use
        num_iterations: Number of optimization steps
        learning_rate: Learning rate for optimization
        initial_noise_scale: Scale of initial random noise
        temperature: Temperature for controlling generation sharpness
        save_trajectory: Whether to save intermediate images
    
    Returns:
        optimized_z: Optimized latent vector
        final_image: Generated image
        trajectory: List of intermediate images (if save_trajectory=True)
    """
    model.eval()
    
    # Get target CLIP text embedding
    with torch.no_grad():
        target_clip_embedding = clip_embedder.get_text_embeddings([target_text])
        target_clip_embedding = target_clip_embedding / target_clip_embedding.norm(dim=-1, keepdim=True)
    
    # Initialize random latent vector
    z = torch.randn(1, model.latent_dim, device=device) * initial_noise_scale
    z.requires_grad = True
    
    # Optimizer
    optimizer = torch.optim.Adam([z], lr=learning_rate)
    
    # Track trajectory
    trajectory = []
    losses = []
    
    # Optimization loop
    pbar = tqdm(range(num_iterations), desc=f"Optimizing for: '{target_text}'")
    for iteration in pbar:
        optimizer.zero_grad()
        
        # Generate image from current latent
        generated_image = model.decode(z, condition_embedding)
        
        # Convert to RGB for CLIP (repeat grayscale to 3 channels)
        generated_image_rgb = generated_image.repeat(1, 3, 1, 1)
        
        # Normalize to [-1, 1] for CLIP
        generated_image_rgb = generated_image_rgb * 2 - 1
        
        # Get CLIP vision embedding
        # We need to resize to 224x224 for CLIP
        generated_image_224 = F.interpolate(
            generated_image_rgb, 
            size=(224, 224), 
            mode='bilinear', 
            align_corners=False
        )
        
        # Get CLIP image features
        with torch.no_grad():
            # Use CLIP's vision model
            image_features = clip_embedder.model.get_image_features(pixel_values=generated_image_224)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        # Compute CLIP loss (cosine similarity)
        clip_similarity = F.cosine_similarity(image_features, target_clip_embedding)
        clip_loss = -clip_similarity.mean()  # Maximize similarity = minimize negative similarity
        
        # Optional: Add regularization to keep z from diverging
        reg_loss = 0.01 * (z ** 2).mean()
        
        # Total loss
        loss = clip_loss + reg_loss
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Track progress
        losses.append(loss.item())
        
        if save_trajectory and (iteration % (num_iterations // 20) == 0 or iteration == num_iterations - 1):
            with torch.no_grad():
                img = model.decode(z, condition_embedding)
                trajectory.append(img.cpu().squeeze().numpy())
        
        # Update progress bar
        if iteration % 10 == 0:
            pbar.set_postfix({
                'CLIP Loss': f'{clip_loss.item():.4f}',
                'Similarity': f'{-clip_loss.item():.4f}'
            })
    
    # Generate final image
    with torch.no_grad():
        final_image = model.decode(z, condition_embedding)
    
    return z.detach(), final_image, trajectory, losses


def visualize_optimization_trajectory(trajectory, target_text, save_path=None):
    """
    Visualize the optimization trajectory showing how the image evolves
    """
    num_steps = len(trajectory)
    
    fig, axes = plt.subplots(1, num_steps, figsize=(num_steps * 2, 2))
    
    if num_steps == 1:
        axes = [axes]
    
    for i, img in enumerate(trajectory):
        axes[i].imshow(img, cmap='gray')
        axes[i].axis('off')
        axes[i].set_title(f'Step {i}', fontsize=10)
    
    plt.suptitle(f'CLIP Optimization Trajectory\nTarget: "{target_text}"', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved trajectory to {save_path}')
    else:
        plt.show()
    
    plt.close()


def visualize_comparison(
    random_samples, 
    optimized_samples, 
    prompts,
    num_samples=5,
    save_path=None
):
    """
    Compare random samples vs CLIP-optimized samples
    """
    num_prompts = len(prompts)
    
    fig, axes = plt.subplots(num_prompts * 2, num_samples, 
                            figsize=(num_samples * 2, num_prompts * 4))
    
    for prompt_idx, prompt in enumerate(prompts):
        # Random samples
        for sample_idx in range(num_samples):
            ax = axes[prompt_idx * 2, sample_idx]
            ax.imshow(random_samples[prompt_idx][sample_idx].cpu().squeeze(), cmap='gray')
            ax.axis('off')
            
            if sample_idx == 0:
                ax.text(-0.1, 0.5, f'{prompt}\n(Random)', 
                       transform=ax.transAxes, rotation=0, 
                       va='center', ha='right', fontsize=12, fontweight='bold')
        
        # Optimized samples
        for sample_idx in range(num_samples):
            ax = axes[prompt_idx * 2 + 1, sample_idx]
            ax.imshow(optimized_samples[prompt_idx][sample_idx].cpu().squeeze(), cmap='gray')
            ax.axis('off')
            
            if sample_idx == 0:
                ax.text(-0.1, 0.5, f'{prompt}\n(CLIP-Opt)', 
                       transform=ax.transAxes, rotation=0, 
                       va='center', ha='right', fontsize=12, fontweight='bold',
                       color='green')
    
    plt.suptitle('Random Sampling vs CLIP-Guided Optimization', fontsize=16, y=0.995)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved comparison to {save_path}')
    else:
        plt.show()
    
    plt.close()


def visualize_loss_curve(losses, save_path=None):
    """
    Visualize the optimization loss curve
    """
    plt.figure(figsize=(10, 5))
    plt.plot(losses)
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title('CLIP Loss During Optimization')
    plt.grid(True, alpha=0.3)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved loss curve to {save_path}')
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='CLIP-guided latent space navigation')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt',
                       help='Path to model checkpoint')
    parser.add_argument('--prompt', type=str, default=None,
                       help='Target text prompt for optimization and conditioning')
    parser.add_argument('--category', type=str, default='house',
                       help='Category for conditioning (used if prompt not specified)')
    parser.add_argument('--use_prompt_for_condition', action='store_true',
                       help='Use the prompt text for VAE conditioning instead of category')
    parser.add_argument('--num_samples', type=int, default=5,
                       help='Number of optimized samples to generate')
    parser.add_argument('--num_iterations', type=int, default=500,
                       help='Number of optimization iterations')
    parser.add_argument('--learning_rate', type=float, default=0.05,
                       help='Learning rate for optimization')
    parser.add_argument('--show_trajectory', action='store_true',
                       help='Show optimization trajectory for first sample')
    parser.add_argument('--compare_random', action='store_true',
                       help='Compare with random sampling')
    parser.add_argument('--output_dir', type=str, default='results/clip_optimization',
                       help='Output directory')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load checkpoint
    print(f'\nLoading checkpoint: {args.checkpoint}')
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Get categories
    if 'categories' in checkpoint:
        categories = checkpoint['categories']
    else:
        categories = [str(i) for i in range(10)]
    
    # Initialize CLIP embedder (moved up)
    print('Loading CLIP model...')
    clip_embedder = CLIPTextEmbedder(device=device)
    
    # Determine target prompt
    if args.prompt is None:
        args.prompt = f"A sketch of a {args.category}"
    
    # Get condition embedding
    if args.use_prompt_for_condition:
        # Use the prompt itself for conditioning
        print(f"Using prompt for VAE conditioning: '{args.prompt}'")
        condition_embedding = clip_embedder.get_text_embeddings([args.prompt])
        clip_dim = condition_embedding.shape[1]
    else:
        # Use category from checkpoint
        if 'clip_embeddings' in checkpoint:
            clip_embeddings = checkpoint['clip_embeddings']
            if args.category in categories:
                cat_idx = categories.index(args.category)
                condition_embedding = clip_embeddings[cat_idx:cat_idx+1]
            else:
                print(f"Warning: Category '{args.category}' not found. Using first category.")
                condition_embedding = clip_embeddings[0:1]
            clip_dim = clip_embeddings.shape[1]
        else:
            print("Error: No CLIP embeddings found in checkpoint")
            return
    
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
    
    print(f'\n{"="*80}')
    print('Configuration')
    print(f'{"="*80}')
    print(f'Target prompt: "{args.prompt}"')
    if args.use_prompt_for_condition:
        print(f'VAE conditioning: Using prompt directly')
    else:
        print(f'VAE conditioning: Category "{args.category}"')
    print(f'Optimization iterations: {args.num_iterations}')
    print(f'Learning rate: {args.learning_rate}')
    
    # Generate optimized samples
    print(f'\n{"="*80}')
    print('Generating CLIP-Optimized Samples')
    print(f'{"="*80}')
    
    optimized_samples = []
    all_losses = []
    
    for i in range(args.num_samples):
        print(f'\nOptimizing sample {i+1}/{args.num_samples}...')
        
        save_trajectory = args.show_trajectory and i == 0
        
        z_opt, img_opt, trajectory, losses = clip_guided_latent_optimization(
            model=model,
            clip_embedder=clip_embedder,
            target_text=args.prompt,
            condition_embedding=condition_embedding,
            device=device,
            num_iterations=args.num_iterations,
            learning_rate=args.learning_rate,
            save_trajectory=save_trajectory
        )
        
        optimized_samples.append(img_opt)
        all_losses.append(losses)
        
        # Show trajectory for first sample
        if save_trajectory and trajectory:
            save_path = f'{args.output_dir}/trajectory_{args.category}.png'
            visualize_optimization_trajectory(trajectory, args.prompt, save_path=save_path)
    
    # Visualize optimized samples
    fig, axes = plt.subplots(1, args.num_samples, figsize=(args.num_samples * 2, 2))
    
    if args.num_samples == 1:
        axes = [axes]
    
    for i, img in enumerate(optimized_samples):
        axes[i].imshow(img.cpu().squeeze(), cmap='gray')
        axes[i].axis('off')
        axes[i].set_title(f'Sample {i+1}', fontsize=10)
    
    plt.suptitle(f'CLIP-Optimized Samples\nPrompt: "{args.prompt}"', fontsize=14)
    plt.tight_layout()
    
    save_path = f'{args.output_dir}/optimized_{args.category}.png'
    os.makedirs(args.output_dir, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'\nSaved optimized samples to {save_path}')
    plt.close()
    
    # Plot loss curves
    if len(all_losses) > 0:
        visualize_loss_curve(all_losses[0], save_path=f'{args.output_dir}/loss_curve_{args.category}.png')
    
    # Compare with random sampling
    if args.compare_random:
        print(f'\n{"="*80}')
        print('Generating Random Samples for Comparison')
        print(f'{"="*80}')
        
        random_samples = []
        for i in range(args.num_samples):
            with torch.no_grad():
                z_random = torch.randn(1, model.latent_dim, device=device)
                img_random = model.decode(z_random, condition_embedding)
                random_samples.append(img_random)
        
        # Create comparison visualization
        visualize_comparison(
            [random_samples],
            [optimized_samples],
            [args.prompt],
            num_samples=args.num_samples,
            save_path=f'{args.output_dir}/comparison_{args.category}.png'
        )
    
    print(f'\n{"="*80}')
    print('CLIP Optimization Complete!')
    print(f'{"="*80}')
    print(f'Results saved in: {args.output_dir}/')


if __name__ == '__main__':
    main()

