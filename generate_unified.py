"""
Script to generate sketches from the unified model (single + two-object)
"""

import torch
import matplotlib.pyplot as plt
import argparse
import os
import numpy as np

from cvae_clip import ConditionalVAE
from clip_embeddings import CLIPTextEmbedder


def load_unified_model(checkpoint_path, device='cuda'):
    """
    Load trained unified model and metadata from checkpoint
    
    Returns:
        model, clip_embeddings, texts, metadata
    """
    print(f'Loading checkpoint: {checkpoint_path}')
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get metadata
    clip_embeddings = checkpoint['clip_embeddings']
    texts = checkpoint['texts']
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
    
    return model, clip_embeddings, texts, metadata


def generate_from_prompt(model, embedder, prompt, num_samples=10, device='cuda'):
    """
    Generate sketches from a custom text prompt
    """
    model.eval()
    
    # Get CLIP embedding
    c = embedder.get_text_embeddings([prompt])
    c = c.repeat(num_samples, 1)
    
    # Generate samples
    samples = model.sample(c, num_samples=num_samples, device=device)
    
    return samples


def visualize_samples(samples, prompt, save_path=None):
    """
    Visualize generated samples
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
    
    plt.suptitle(f'Generated: "{prompt}"', fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved to {save_path}')
    else:
        plt.show()
    
    plt.close()


def generate_comparison_grid(model, embedder, prompts, num_samples_per_prompt=5, 
                            save_path=None, device='cuda'):
    """
    Generate a comparison grid for multiple prompts
    """
    model.eval()
    
    all_samples = []
    for prompt in prompts:
        samples = generate_from_prompt(model, embedder, prompt, 
                                      num_samples=num_samples_per_prompt, device=device)
        all_samples.append(samples)
    
    num_prompts = len(prompts)
    
    # Create grid
    fig, axes = plt.subplots(num_prompts, num_samples_per_prompt,
                            figsize=(num_samples_per_prompt*2, num_prompts*2))
    
    if num_prompts == 1:
        axes = axes.reshape(1, -1)
    
    for i, prompt in enumerate(prompts):
        for j in range(num_samples_per_prompt):
            ax = axes[i, j]
            ax.imshow(all_samples[i][j].cpu().squeeze(), cmap='gray')
            ax.axis('off')
            
            if j == 0:
                # Shorten prompt for display
                display_prompt = prompt.replace('a sketch of ', '').replace('a ', '')
                ax.text(-0.5, 0.5, display_prompt, 
                       transform=ax.transAxes, rotation=90,
                       va='center', ha='right', fontsize=9, fontweight='bold')
    
    plt.suptitle('Unified Model: Multiple Prompts', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved comparison grid to {save_path}')
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Generate sketches from unified model')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_unified_model.pt',
                       help='Path to model checkpoint')
    parser.add_argument('--prompt', type=str, default=None,
                       help='Text prompt to generate (e.g., "a sketch of a house")')
    parser.add_argument('--num_samples', type=int, default=10,
                       help='Number of samples to generate')
    parser.add_argument('--output_dir', type=str, default='results/unified_inference',
                       help='Output directory for generated images')
    parser.add_argument('--compare', action='store_true',
                       help='Generate comparison grid with example prompts')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load model and metadata
    model, clip_embeddings, texts, metadata = load_unified_model(args.checkpoint, device)
    
    categories = metadata.get('categories', [])
    print(f'\nAvailable categories: {", ".join(categories)}')
    
    # Initialize CLIP embedder for custom prompts
    embedder = CLIPTextEmbedder(device=device)
    
    if args.compare:
        # Generate comparison grid
        print('\nGenerating comparison grid...')
        
        # Example prompts mixing single and two-object
        example_prompts = [
            "a sketch of a house",
            "a sketch of a car",
            "a sketch of a house and a car",
            "a sketch of two houses",
            "a sketch of a tree",
            "a sketch of an apple and a tree",
        ]
        
        # Filter to available categories
        if categories:
            available_prompts = []
            for prompt in example_prompts:
                # Check if categories in prompt are available
                valid = True
                for cat in categories:
                    if cat in prompt:
                        valid = True
                        break
                if valid or len(available_prompts) < 6:
                    available_prompts.append(prompt)
            example_prompts = available_prompts[:6]
        
        generate_comparison_grid(
            model, embedder, example_prompts,
            num_samples_per_prompt=8,
            save_path=f'{args.output_dir}/comparison_grid.png',
            device=device
        )
        
        # Also generate individual samples
        for prompt in example_prompts:
            safe_name = prompt.replace('a sketch of ', '').replace('a ', '').replace(' ', '_')
            samples = generate_from_prompt(model, embedder, prompt, 
                                          num_samples=args.num_samples, device=device)
            visualize_samples(samples, prompt, 
                            save_path=f'{args.output_dir}/{safe_name}.png')
    
    elif args.prompt:
        # Generate for specific prompt
        print(f'\nGenerating {args.num_samples} samples for: "{args.prompt}"')
        
        samples = generate_from_prompt(model, embedder, args.prompt,
                                      num_samples=args.num_samples, device=device)
        
        safe_name = args.prompt.replace(' ', '_').replace('/', '_')[:50]
        save_path = f'{args.output_dir}/{safe_name}.png'
        visualize_samples(samples, args.prompt, save_path=save_path)
    
    else:
        # Interactive mode - show examples
        print('\n' + '='*60)
        print('Interactive Generation Mode')
        print('='*60)
        print('\nExample commands:')
        print('\n1. Single objects:')
        for cat in categories[:5]:
            print(f'   python generate_unified.py --prompt "a sketch of a {cat}"')
        
        print('\n2. Two objects:')
        if len(categories) >= 2:
            print(f'   python generate_unified.py --prompt "a sketch of a {categories[0]} and a {categories[1]}"')
            print(f'   python generate_unified.py --prompt "a sketch of two {categories[0]}s"')
        
        print('\n3. Comparison grid:')
        print('   python generate_unified.py --compare')
        
        print('\n4. Custom prompts:')
        print('   python generate_unified.py --prompt "your custom prompt here"')
        
        # Generate a few examples
        print('\n' + '='*60)
        print('Generating sample outputs...')
        print('='*60)
        
        if categories:
            # Single object example
            prompt1 = f"a sketch of a {categories[0]}"
            print(f'\n1. {prompt1}')
            samples1 = generate_from_prompt(model, embedder, prompt1, 
                                           num_samples=8, device=device)
            visualize_samples(samples1, prompt1, 
                            save_path=f'{args.output_dir}/example_single_{categories[0]}.png')
            
            # Two object example
            if len(categories) >= 2:
                prompt2 = f"a sketch of a {categories[0]} and a {categories[1]}"
                print(f'2. {prompt2}')
                samples2 = generate_from_prompt(model, embedder, prompt2,
                                               num_samples=8, device=device)
                visualize_samples(samples2, prompt2,
                                save_path=f'{args.output_dir}/example_two_{categories[0]}_{categories[1]}.png')
            
            # Same object twice
            prompt3 = f"a sketch of two {categories[0]}s"
            print(f'3. {prompt3}')
            samples3 = generate_from_prompt(model, embedder, prompt3,
                                           num_samples=8, device=device)
            visualize_samples(samples3, prompt3,
                            save_path=f'{args.output_dir}/example_two_same_{categories[0]}.png')
    
    print('\nDone!')


if __name__ == '__main__':
    main()

