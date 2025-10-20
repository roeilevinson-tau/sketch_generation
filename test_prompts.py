"""
Script to test different text prompts for conditional generation.
This helps explore how different phrasings affect the generated sketches.
"""

import torch
import matplotlib.pyplot as plt
import os
from cvae_clip import ConditionalVAE
from clip_embeddings import CLIPTextEmbedder


def generate_samples_from_prompts(model, clip_embedder, prompts, num_samples=5, device='cuda'):
    """
    Generate samples for different text prompts
    
    Args:
        model: Trained cVAE model
        clip_embedder: CLIP text embedder
        prompts: List of text prompts
        num_samples: Number of samples to generate per prompt
        device: Device to use
    
    Returns:
        samples: List of generated sample tensors
    """
    model.eval()
    all_samples = []
    
    with torch.no_grad():
        for prompt in prompts:
            # Get CLIP embedding for this prompt
            embedding = clip_embedder.get_text_embeddings([prompt])
            
            # Repeat for multiple samples
            c = embedding.repeat(num_samples, 1)
            
            # Generate samples
            samples = model.sample(c, num_samples=num_samples, device=device)
            all_samples.append(samples)
    
    return all_samples


def visualize_prompt_comparison(prompts, samples, save_path='results/prompt_comparison.png'):
    """
    Visualize samples generated from different prompts
    
    Args:
        prompts: List of text prompts
        samples: List of sample tensors (one per prompt)
        save_path: Path to save visualization
    """
    num_prompts = len(prompts)
    num_samples = len(samples[0])
    
    fig, axes = plt.subplots(num_prompts, num_samples, 
                            figsize=(num_samples*2, num_prompts*2))
    
    # Handle single row case
    if num_prompts == 1:
        axes = axes.reshape(1, -1)
    
    for prompt_idx, prompt in enumerate(prompts):
        for sample_idx in range(num_samples):
            ax = axes[prompt_idx, sample_idx]
            ax.imshow(samples[prompt_idx][sample_idx].cpu().squeeze(), cmap='gray')
            ax.axis('off')
            
            # Add prompt text on the left
            if sample_idx == 0:
                # Truncate long prompts
                display_prompt = prompt if len(prompt) <= 30 else prompt[:27] + "..."
                ax.text(-0.1, 0.5, display_prompt, 
                       transform=ax.transAxes, rotation=0, 
                       va='center', ha='right', fontsize=16, fontweight='bold')
    
    plt.suptitle('Prompt Comparison: How Different Texts Affect Generation', 
                fontsize=16, y=0.995)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Saved to {save_path}')
    plt.close()


# Example prompts for different categories
PROMPT_EXAMPLES = {
    'house': [
        "A drawing of a house",
        "A sketch of a house",
        "A sketch of a home",        # synonym: home
        "A sketch of a building",    # synonym: building
        "A sketch of a residence",   # synonym: residence
        "A drawing of a dwelling",   # synonym: dwelling
        "House",
        "Home",
    ],
    
    'car': [
        "A drawing of a car",
        "A sketch of a car",
        "A sketch of an automobile",  # synonym: automobile
        "A sketch of a vehicle",      # synonym: vehicle
        "A drawing of an auto",       # synonym: auto
        "A sketch of a motorcar",     # synonym: motorcar
        "Car",
        "Automobile",
    ],
    
    'apple': [
        "A drawing of an apple",
        "A sketch of an apple",
        "A sketch of a fruit",        # category
        "A drawing of a pome",        # technical term
        "Apple",
        "Apple fruit",
        "A red apple",
        "Round fruit",
    ],
    
    'tree': [
        "A drawing of a tree",
        "A sketch of a tree",
        "A sketch of a plant",        # broader category
        "A drawing of a sapling",     # young tree
        "A sketch of timber",         # related concept
        "Tree",
        "Tall plant",
        "Woody plant",
    ],
    
    'fish': [
        "A drawing of a fish",
        "A sketch of a fish",
        "A sketch of a seafood",      # related concept
        "A drawing of an aquatic animal",  # descriptive
        "A sketch of marine life",    # broader category
        "Fish",
        "Swimming creature",
        "Underwater animal",
    ],
    
    'star': [
        "A drawing of a star",
        "A sketch of a star",
        "A sketch of a celestial body",  # technical
        "A drawing of an asterisk",      # similar shape
        "A sketch of a stellar object",  # synonym
        "Star",
        "Five-pointed star",
        "Star shape",
    ],
    
    'clock': [
        "A drawing of a clock",
        "A sketch of a clock",
        "A sketch of a timepiece",    # synonym
        "A drawing of a timer",       # related
        "A sketch of a chronometer",  # formal synonym
        "Clock",
        "Timepiece",
        "Time display",
    ],
    
    'cloud': [
        "A drawing of a cloud",
        "A sketch of a cloud",
        "A sketch of vapor",          # what clouds are made of
        "A drawing of mist",          # related concept
        "A sketch of a cumulus",      # cloud type
        "Cloud",
        "Sky object",
        "Atmospheric formation",
    ],
    
    'carrot': [
        "A drawing of a carrot",
        "A sketch of a carrot",
        "A sketch of a vegetable",    # category
        "A drawing of a root",        # type of vegetable
        "A sketch of produce",        # broader term
        "Carrot",
        "Orange vegetable",
        "Root vegetable",
    ],
    
    'rabbit': [
        "A drawing of a rabbit",
        "A sketch of a rabbit",
        "A sketch of a bunny",        # common synonym
        "A drawing of a hare",        # similar animal
        "A sketch of a cottontail",   # type of rabbit
        "A drawing of a lagomorph",   # scientific term
        "Rabbit",
        "Bunny",
    ],
}


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Test different text prompts for generation')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt',
                       help='Path to model checkpoint')
    parser.add_argument('--category', type=str, default='house',
                       choices=list(PROMPT_EXAMPLES.keys()),
                       help='Category to test prompts for')
    parser.add_argument('--num_samples', type=int, default=5,
                       help='Number of samples to generate per prompt')
    parser.add_argument('--output_dir', type=str, default='results/prompt_tests',
                       help='Output directory for results')
    parser.add_argument('--custom_prompts', type=str, nargs='+', default=None,
                       help='Custom prompts to test (space-separated)')
    parser.add_argument('--test_all', action='store_true',
                       help='Test all categories')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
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
    
    # Determine which categories to test
    if args.test_all:
        categories_to_test = list(PROMPT_EXAMPLES.keys())
    else:
        categories_to_test = [args.category]
    
    # Test each category
    for category in categories_to_test:
        print(f'\n{"="*80}')
        print(f'Testing prompts for: {category.upper()}')
        print(f'{"="*80}')
        
        # Get prompts
        if args.custom_prompts and not args.test_all:
            prompts = args.custom_prompts
            print(f'Using custom prompts: {prompts}')
        else:
            prompts = PROMPT_EXAMPLES[category]
            print(f'Using predefined prompts:')
            for i, prompt in enumerate(prompts, 1):
                print(f'  {i}. "{prompt}"')
        
        # Generate samples
        print(f'\nGenerating {args.num_samples} samples per prompt...')
        samples = generate_samples_from_prompts(
            model, clip_embedder, prompts, 
            num_samples=args.num_samples, device=device
        )
        
        # Visualize
        save_path = f'{args.output_dir}/{category}_prompt_comparison.png'
        visualize_prompt_comparison(prompts, samples, save_path=save_path)
        
        print(f'Results saved to: {save_path}')
    
    if args.test_all:
        print(f'\n{"="*80}')
        print('All categories tested!')
        print(f'Results saved in: {args.output_dir}/')
        print(f'{"="*80}')


if __name__ == '__main__':
    main()

