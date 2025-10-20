"""
Script to generate sketches from custom text prompts using the trained cVAE model.
This allows you to input any text description and get a generated sketch.
"""

import torch
import matplotlib.pyplot as plt
import argparse
import os
from cvae_clip import ConditionalVAE
from clip_embeddings import CLIPTextEmbedder


def generate_sketch_from_prompt(model, clip_embedder, prompt, num_samples=1, device='cuda'):
    """
    Generate sketch from a custom text prompt
    
    Args:
        model: Trained cVAE model
        clip_embedder: CLIP text embedder
        prompt: Text description of the sketch
        num_samples: Number of samples to generate
        device: Device to use
    
    Returns:
        samples: Generated sketch tensors
    """
    model.eval()
    
    with torch.no_grad():
        # Get CLIP embedding for the prompt
        embedding = clip_embedder.get_text_embeddings([prompt])
        
        # Repeat for multiple samples if needed
        c = embedding.repeat(num_samples, 1)
        
        # Generate samples
        samples = model.sample(c, num_samples=num_samples, device=device)
    
    return samples


def visualize_sketches(samples, prompt, save_path=None, show_plot=True):
    """
    Visualize generated sketches
    
    Args:
        samples: Generated sketch tensors
        prompt: Original text prompt
        save_path: Path to save the image
        show_plot: Whether to display the plot
    """
    num_samples = len(samples)
    
    if num_samples == 1:
        fig, ax = plt.subplots(1, 1, figsize=(4, 4))
        ax.imshow(samples[0].cpu().squeeze(), cmap='gray')
        ax.axis('off')
        ax.set_title(f'Generated: "{prompt}"', fontsize=12, fontweight='bold')
    else:
        # Create grid for multiple samples
        cols = min(5, num_samples)  # Max 5 columns
        rows = (num_samples + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(cols*2, rows*2))
        
        # Handle different subplot configurations
        if rows == 1 and cols == 1:
            # Single subplot
            axes = [axes]
        elif rows == 1:
            # Single row, multiple columns
            axes = axes.flatten()
        elif cols == 1:
            # Single column, multiple rows
            axes = axes.flatten()
        else:
            # Multiple rows and columns
            axes = axes.flatten()
        
        for i in range(num_samples):
            ax = axes[i]
            ax.imshow(samples[i].cpu().squeeze(), cmap='gray')
            ax.axis('off')
        
        # Hide unused subplots
        for i in range(num_samples, len(axes)):
            axes[i].axis('off')
        
        plt.suptitle(f'Generated Sketches: "{prompt}"', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved to {save_path}')
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def main():
    parser = argparse.ArgumentParser(description='Generate sketches from custom text prompts')
    parser.add_argument('--prompt', type=str, required=True,
                       help='Text description of the sketch to generate')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt',
                       help='Path to model checkpoint')
    parser.add_argument('--num_samples', type=int, default=1,
                       help='Number of samples to generate')
    parser.add_argument('--output', type=str, default=None,
                       help='Output path to save the generated image')
    parser.add_argument('--no_display', action='store_true',
                       help='Do not display the plot (only save)')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cuda, cpu)')
    
    args = parser.parse_args()
    
    # Device selection
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f'Using device: {device}')
    print(f'Prompt: "{args.prompt}"')
    print(f'Number of samples: {args.num_samples}')
    
    # Load checkpoint
    print(f'\nLoading checkpoint: {args.checkpoint}')
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Get CLIP embeddings info
    if 'clip_embeddings' in checkpoint:
        clip_dim = checkpoint['clip_embeddings'].shape[1]
    else:
        clip_dim = 512  # Default CLIP dimension
    
    # Initialize CLIP embedder
    print('Loading CLIP model...')
    clip_embedder = CLIPTextEmbedder(device=device)
    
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
    
    print(f'Model loaded successfully (trained for {checkpoint["epoch"]} epochs)')
    
    # Generate sketch
    print(f'\nGenerating sketch...')
    samples = generate_sketch_from_prompt(
        model, clip_embedder, args.prompt, 
        num_samples=args.num_samples, device=device
    )
    
    # Visualize results
    output_path = args.output
    if output_path is None:
        # Create default output path
        safe_prompt = "".join(c for c in args.prompt if c.isalnum() or c in (' ', '-', '_')).rstrip()
        safe_prompt = safe_prompt.replace(' ', '_')[:50]  # Limit length
        output_path = f'results/custom_sketches/{safe_prompt}.png'
    
    visualize_sketches(
        samples, args.prompt, 
        save_path=output_path, 
        show_plot=not args.no_display
    )
    
    print(f'\nDone! Generated {args.num_samples} sketch(es) for prompt: "{args.prompt}"')


if __name__ == '__main__':
    main()
