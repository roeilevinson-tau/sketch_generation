import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import os

from cvae_clip import ConditionalVAE, vae_loss
from clip_embeddings import create_clip_embeddings_cache
from quickdraw_dataset import create_quickdraw_dataloaders


def train_cvae(
    model, 
    train_loader, 
    optimizer, 
    epoch, 
    device, 
    clip_embeddings,
    beta=1.0,
    log_interval=100
):
    """
    Train the cVAE for one epoch
    """
    model.train()
    train_loss = 0
    train_recon_loss = 0
    train_kl_loss = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    for batch_idx, (data, labels) in enumerate(pbar):
        data = data.to(device)
        labels = labels.to(device)
        
        # Get CLIP embeddings for the labels
        c = clip_embeddings[labels]
        
        optimizer.zero_grad()
        
        # Forward pass
        recon_batch, mu, logvar = model(data, c)
        
        # Compute loss
        loss, recon_loss, kl_loss = vae_loss(recon_batch, data, mu, logvar, beta=beta)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        train_recon_loss += recon_loss.item()
        train_kl_loss += kl_loss.item()
        
        if batch_idx % log_interval == 0:
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Recon': f'{recon_loss.item():.4f}',
                'KL': f'{kl_loss.item():.4f}'
            })
    
    avg_loss = train_loss / len(train_loader)
    avg_recon = train_recon_loss / len(train_loader)
    avg_kl = train_kl_loss / len(train_loader)
    
    return avg_loss, avg_recon, avg_kl


def test_cvae(model, test_loader, device, clip_embeddings, beta=1.0):
    """
    Evaluate the cVAE on test set
    """
    model.eval()
    test_loss = 0
    test_recon_loss = 0
    test_kl_loss = 0
    
    with torch.no_grad():
        for data, labels in test_loader:
            data = data.to(device)
            labels = labels.to(device)
            
            # Get CLIP embeddings for the labels
            c = clip_embeddings[labels]
            
            # Forward pass
            recon_batch, mu, logvar = model(data, c)
            
            # Compute loss
            loss, recon_loss, kl_loss = vae_loss(recon_batch, data, mu, logvar, beta=beta)
            
            test_loss += loss.item()
            test_recon_loss += recon_loss.item()
            test_kl_loss += kl_loss.item()
    
    avg_loss = test_loss / len(test_loader)
    avg_recon = test_recon_loss / len(test_loader)
    avg_kl = test_kl_loss / len(test_loader)
    
    print(f'Test Loss: {avg_loss:.4f}, Recon: {avg_recon:.4f}, KL: {avg_kl:.4f}')
    
    return avg_loss, avg_recon, avg_kl


def visualize_reconstruction(model, test_loader, device, clip_embeddings, categories, save_path='results/reconstruction.png'):
    """
    Visualize original vs reconstructed images
    """
    model.eval()
    num_classes = len(categories)
    
    # Get a batch of test data
    data, labels = next(iter(test_loader))
    data = data.to(device)
    labels = labels.to(device)
    
    # Select one image per category
    selected_images = []
    selected_labels = []
    for cat_idx in range(num_classes):
        mask = labels == cat_idx
        if mask.any():
            idx = mask.nonzero()[0]
            selected_images.append(data[idx])
            selected_labels.append(labels[idx])
    
    if len(selected_images) == num_classes:
        selected_images = torch.cat(selected_images)
        selected_labels = torch.cat(selected_labels)
    else:
        # If not all categories found, just use first num_classes images
        selected_images = data[:num_classes]
        selected_labels = labels[:num_classes]
    
    # Get CLIP embeddings
    c = clip_embeddings[selected_labels]
    
    # Reconstruct
    with torch.no_grad():
        recon_images, _, _ = model(selected_images, c)
    
    # Plot - adjust figure size based on image dimensions
    image_size = selected_images.shape[-1]  # Get the actual image size
    fig_width = min(20, num_classes * (image_size / 16))  # Scale figure width based on image size
    fig_height = min(8, 2 * (image_size / 16))  # Scale figure height based on image size
    
    fig, axes = plt.subplots(2, num_classes, figsize=(fig_width, fig_height))
    for i in range(len(selected_images)):
        # Original
        axes[0, i].imshow(selected_images[i].cpu().squeeze(), cmap='gray')
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Original', fontsize=12)
        # Show category name
        cat_name = categories[selected_labels[i].item()]
        axes[0, i].text(0.5, -0.1, cat_name, 
                        transform=axes[0, i].transAxes, ha='center', fontsize=8)
        
        # Reconstructed
        axes[1, i].imshow(recon_images[i].cpu().squeeze(), cmap='gray')
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Reconstructed', fontsize=12)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Saved reconstruction visualization to {save_path}')
    plt.close()


def generate_conditional_samples(
    model, 
    clip_embeddings,
    categories,
    device, 
    num_samples_per_category=10,
    save_path='results/conditional_generation.png'
):
    """
    Generate samples conditioned on specific CLIP embeddings for each category
    """
    model.eval()
    num_classes = len(categories)
    
    all_samples = []
    
    for cat_idx in range(num_classes):
        # Get CLIP embedding for this category
        c = clip_embeddings[cat_idx].unsqueeze(0).repeat(num_samples_per_category, 1)
        
        # Generate samples
        samples = model.sample(c, num_samples=num_samples_per_category, device=device)
        all_samples.append(samples)
    
    # Get image size from the generated samples
    image_size = all_samples[0][0].shape[-1]
    
    # Adjust figure size based on image dimensions
    fig_width = min(20, num_samples_per_category * (image_size / 14))
    fig_height = min(20, num_classes * (image_size / 14))
    
    # Plot
    fig, axes = plt.subplots(num_classes, num_samples_per_category, 
                            figsize=(fig_width, fig_height))
    
    for cat_idx in range(num_classes):
        for sample_idx in range(num_samples_per_category):
            ax = axes[cat_idx, sample_idx]
            ax.imshow(all_samples[cat_idx][sample_idx].cpu().squeeze(), cmap='gray')
            ax.axis('off')
            
            if sample_idx == 0:
                ax.text(-0.5, 0.5, categories[cat_idx], 
                       transform=ax.transAxes, rotation=90, 
                       va='center', ha='right', fontsize=10, fontweight='bold')
    
    plt.suptitle('Conditional Generation: Samples for Each Category', fontsize=16, y=0.995)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Saved conditional generation visualization to {save_path}')
    plt.close()


def plot_training_curves(history, save_path='results/training_curves.png'):
    """
    Plot training and test loss curves
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Total loss
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train')
    axes[0].plot(epochs, history['test_loss'], 'r-', label='Test')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Total Loss')
    axes[0].set_title('Total Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Reconstruction loss
    axes[1].plot(epochs, history['train_recon'], 'b-', label='Train')
    axes[1].plot(epochs, history['test_recon'], 'r-', label='Test')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Reconstruction Loss')
    axes[1].set_title('Reconstruction Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # KL divergence
    axes[2].plot(epochs, history['train_kl'], 'b-', label='Train')
    axes[2].plot(epochs, history['test_kl'], 'r-', label='Test')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('KL Divergence')
    axes[2].set_title('KL Divergence')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Saved training curves to {save_path}')
    plt.close()


def main():
    # Hyperparameters
    batch_size = 128
    epochs = 20
    learning_rate = 1e-3
    latent_dim = 128
    beta = 1.0  # β-VAE parameter
    seed = 42
    max_samples_per_category = 10000  # Limit samples per category to speed up training
    image_size = 64  # Upscaled image size (original is 28x28)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Set random seed for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    # Load QuickDraw dataset
    print('='*80)
    print('Loading QuickDraw Dataset')
    print('='*80)
    
    # Fix for Windows multiprocessing issue
    import platform
    num_workers = 0 if platform.system() == 'Windows' else 4
    
    train_loader, test_loader, categories = create_quickdraw_dataloaders(
        data_dir='./data',
        train_split=0.8,
        batch_size=batch_size,
        max_samples_per_category=max_samples_per_category,
        num_workers=num_workers,
        seed=seed,
        image_size=image_size
    )
    
    print(f'\nCategories: {categories}')
    print(f'Number of categories: {len(categories)}')
    
    # Create CLIP embeddings for QuickDraw categories
    print('\n' + '='*80)
    print('Creating CLIP Embeddings')
    print('='*80)
    clip_embeddings, texts, clip_dim = create_clip_embeddings_cache(
        device=device, 
        style="descriptive",
        categories=categories,
        dataset_type="quickdraw"
    )
    print(f'CLIP embedding dimension: {clip_dim}')
    
    # Initialize model
    model = ConditionalVAE(
        image_channels=1,
        image_size=image_size,
        latent_dim=latent_dim,
        clip_dim=clip_dim
    ).to(device)
    
    print(f'\nModel architecture:')
    print(model)
    print(f'\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}')
    print(f'Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training history
    history = {
        'train_loss': [], 'train_recon': [], 'train_kl': [],
        'test_loss': [], 'test_recon': [], 'test_kl': []
    }
    
    # Training loop
    print('\n' + '='*80)
    print('Starting Training')
    print('='*80)
    best_test_loss = float('inf')
    
    for epoch in range(1, epochs + 1):
        # Train
        train_loss, train_recon, train_kl = train_cvae(
            model, train_loader, optimizer, epoch, device, clip_embeddings, beta=beta
        )
        
        # Test
        test_loss, test_recon, test_kl = test_cvae(
            model, test_loader, device, clip_embeddings, beta=beta
        )
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_recon'].append(train_recon)
        history['train_kl'].append(train_kl)
        history['test_loss'].append(test_loss)
        history['test_recon'].append(test_recon)
        history['test_kl'].append(test_kl)
        
        print(f'Epoch {epoch}/{epochs} - Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}')
        
        # Save best model
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            os.makedirs('checkpoints', exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_loss': test_loss,
                'clip_embeddings': clip_embeddings,
                'texts': texts,
                'categories': categories
            }, 'checkpoints/best_model.pt')
            print(f'  -> Saved best model (test loss: {test_loss:.4f})')
        
        # Generate samples periodically
        if epoch % 5 == 0 or epoch == epochs:
            visualize_reconstruction(
                model, test_loader, device, clip_embeddings, categories,
                save_path=f'results/reconstruction_epoch_{epoch}.png'
            )
            generate_conditional_samples(
                model, clip_embeddings, categories, device,
                num_samples_per_category=10,
                save_path=f'results/generation_epoch_{epoch}.png'
            )
    
    # Plot training curves
    plot_training_curves(history)
    
    # Load best model and generate final results
    print('\n' + '='*80)
    print('Loading best model for final generation...')
    print('='*80)
    checkpoint = torch.load('checkpoints/best_model.pt')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Final visualizations
    visualize_reconstruction(model, test_loader, device, clip_embeddings, categories)
    generate_conditional_samples(model, clip_embeddings, categories, device, num_samples_per_category=10)
    
    print('\n' + '='*80)
    print('Training completed!')
    print('='*80)
    print('\nResults saved in:')
    print('  - checkpoints/best_model.pt')
    print('  - results/reconstruction.png')
    print('  - results/conditional_generation.png')
    print('  - results/training_curves.png')
    print('\nQuickDraw Dataset:')
    print(f'  - Categories: {", ".join(categories)}')
    print(f'  - Image size: {image_size}x{image_size} pixels (upscaled from 28x28)')
    print('\nCLIP Conditioning:')
    print('  - CLIP embeddings are extracted from pre-trained CLIP text encoder')
    print('  - Text prompts used for each category:')
    for i, text in enumerate(texts):
        print(f'      {i} ({categories[i]}): "{text}"')
    print('  - CLIP embeddings (512-dim) are projected to 256-dim in both encoder and decoder')
    print('  - Conditioning is done via concatenation:')
    print('      * Encoder: concat(image_features, projected_CLIP_embedding) -> latent z')
    print('      * Decoder: concat(latent_z, projected_CLIP_embedding) -> reconstructed_image')
    print('  - The model learns to generate sketches conditioned on semantic text embeddings')


if __name__ == '__main__':
    main()

