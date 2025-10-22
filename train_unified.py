"""
Training script for unified CVAE model (single + two-object sketches)
"""
import torch
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import os

from cvae_clip import ConditionalVAE, vae_loss
from clip_embeddings import CLIPTextEmbedder
from unified_dataset import create_unified_dataloaders


def create_unified_clip_embeddings(dataset, device='cuda'):
    """
    Create CLIP embeddings for all labels in the unified dataset
    
    Args:
        dataset: UnifiedSketchDataset instance
        device: Device to use
    
    Returns:
        embeddings: Tensor of shape (num_labels, clip_dim)
        texts: List of text prompts
    """
    print("\nCreating CLIP embeddings for unified dataset...")
    
    # Create text prompts for each unique label
    texts = []
    for idx in range(len(dataset.metadata['label_to_idx'])):
        text = dataset.get_text_prompt(idx)
        texts.append(text)
    
    # Get CLIP embeddings
    embedder = CLIPTextEmbedder(device=device)
    embeddings = embedder.get_text_embeddings(texts)
    
    print(f"Created {len(texts)} CLIP embeddings")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    print("\nExample text prompts:")
    
    # Show examples of single and two-object prompts
    single_shown = 0
    two_shown = 0
    for i, text in enumerate(texts):
        if single_shown < 5 and '__' not in dataset.idx_to_label[i]:
            print(f"  [Single] {i}: '{text}'")
            single_shown += 1
        elif two_shown < 5 and '__' in dataset.idx_to_label[i]:
            print(f"  [Two]    {i}: '{text}'")
            two_shown += 1
        if single_shown >= 5 and two_shown >= 5:
            break
    
    if len(texts) > 10:
        print(f"  ... and {len(texts) - 10} more")
    
    return embeddings, texts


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
    for batch_idx, (data, labels, _) in enumerate(pbar):  # Note: also get sketch_types but we don't use them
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
        for data, labels, _ in test_loader:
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


def visualize_reconstruction(model, test_loader, dataset, device, clip_embeddings, 
                            num_samples=10, save_path='results/unified_reconstruction.png'):
    """
    Visualize original vs reconstructed images (both single and two-object)
    """
    model.eval()
    
    # Get a batch of test data
    data, labels, sketch_types = next(iter(test_loader))
    data = data.to(device)
    labels = labels.to(device)
    
    # Try to get mix of single and two-object samples
    single_mask = sketch_types == 0
    two_mask = sketch_types == 1
    
    selected_indices = []
    if single_mask.sum() > 0:
        single_indices = torch.where(single_mask)[0][:num_samples//2]
        selected_indices.extend(single_indices.tolist())
    if two_mask.sum() > 0:
        two_indices = torch.where(two_mask)[0][:num_samples//2]
        selected_indices.extend(two_indices.tolist())
    
    if len(selected_indices) < num_samples:
        # If not enough, just take first num_samples
        selected_indices = list(range(min(num_samples, len(data))))
    
    selected_indices = selected_indices[:num_samples]
    
    selected_images = data[selected_indices]
    selected_labels = labels[selected_indices]
    selected_types = sketch_types[selected_indices]
    
    # Get CLIP embeddings
    c = clip_embeddings[selected_labels]
    
    # Reconstruct
    with torch.no_grad():
        recon_images, _, _ = model(selected_images, c)
    
    # Plot
    fig, axes = plt.subplots(2, num_samples, figsize=(num_samples*2, 4))
    
    for i in range(num_samples):
        # Original
        axes[0, i].imshow(selected_images[i].cpu().squeeze(), cmap='gray')
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Original', fontsize=10, loc='left')
        
        # Get label text
        label_idx = selected_labels[i].item()
        label_str = dataset.get_label_string(label_idx)
        sketch_type = 'S' if selected_types[i] == 0 else 'T'
        
        if '__' in label_str:
            cat1, cat2 = label_str.split('__')
            label_text = f"[{sketch_type}] {cat1}+{cat2}"
        else:
            label_text = f"[{sketch_type}] {label_str}"
        
        axes[0, i].text(0.5, -0.1, label_text, 
                       transform=axes[0, i].transAxes, ha='center', fontsize=7)
        
        # Reconstructed
        axes[1, i].imshow(recon_images[i].cpu().squeeze(), cmap='gray')
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Reconstructed', fontsize=10, loc='left')
    
    plt.suptitle('Unified Model: Reconstruction (S=Single, T=Two)', fontsize=12)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Saved reconstruction visualization to {save_path}')
    plt.close()


def generate_conditional_samples(
    model, 
    clip_embeddings,
    dataset,
    device, 
    num_samples_per_label=8,
    max_labels=20,
    save_path='results/unified_generation.png'
):
    """
    Generate samples for different labels (mix of single and two-object)
    """
    model.eval()
    
    # Select subset of labels to visualize (mix of single and two)
    all_labels = list(range(len(dataset.metadata['label_to_idx'])))
    
    # Separate single and two-object labels
    single_labels = [i for i in all_labels if '__' not in dataset.idx_to_label[i]]
    two_labels = [i for i in all_labels if '__' in dataset.idx_to_label[i]]
    
    # Select balanced set
    n_single = min(max_labels // 2, len(single_labels))
    n_two = min(max_labels // 2, len(two_labels))
    
    selected_single = np.linspace(0, len(single_labels)-1, n_single, dtype=int)
    selected_two = np.linspace(0, len(two_labels)-1, n_two, dtype=int)
    
    selected_labels = [single_labels[i] for i in selected_single] + [two_labels[i] for i in selected_two]
    
    all_samples = []
    label_texts = []
    
    for label_idx in selected_labels:
        # Get CLIP embedding for this label
        c = clip_embeddings[label_idx].unsqueeze(0).repeat(num_samples_per_label, 1)
        
        # Generate samples
        samples = model.sample(c, num_samples=num_samples_per_label, device=device)
        all_samples.append(samples)
        
        # Get label text
        label_str = dataset.get_label_string(label_idx)
        if '__' in label_str:
            cat1, cat2 = label_str.split('__')
            label_texts.append(f"{cat1}+{cat2}")
        else:
            label_texts.append(label_str)
    
    num_labels = len(selected_labels)
    
    # Plot
    fig, axes = plt.subplots(num_labels, num_samples_per_label, 
                            figsize=(num_samples_per_label*1.5, num_labels*1.5))
    
    if num_labels == 1:
        axes = axes.reshape(1, -1)
    
    for label_idx in range(num_labels):
        for sample_idx in range(num_samples_per_label):
            ax = axes[label_idx, sample_idx]
            ax.imshow(all_samples[label_idx][sample_idx].cpu().squeeze(), cmap='gray')
            ax.axis('off')
            
            if sample_idx == 0:
                ax.text(-0.5, 0.5, label_texts[label_idx], 
                       transform=ax.transAxes, rotation=90, 
                       va='center', ha='right', fontsize=9, fontweight='bold')
    
    plt.suptitle('Unified Model: Conditional Generation', fontsize=14, y=0.995)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Saved conditional generation visualization to {save_path}')
    plt.close()


def plot_training_curves(history, save_path='results/unified_training_curves.png'):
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
    # Hyperparameters - OPTIMIZED FOR BETTER QUALITY
    batch_size = 64
    epochs = 30  # Increased from 50 for better convergence
    learning_rate = 1e-3
    latent_dim = 128
    beta = 0.3  # Reduced from 1.0 for SHARPER images (less blur)
    seed = 42
    image_size = 64
    data_dir = './data_unified'
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Print quality optimization settings
    print('\n' + '='*80)
    print('QUALITY OPTIMIZATION SETTINGS')
    print('='*80)
    print(f'✓ Training on 3 categories only (house, car, tree)')
    print(f'✓ Increased epochs: {epochs} (was 50)')
    print(f'✓ Reduced beta: {beta} (was 1.0) - for SHARPER images')
    print(f'✓ Increased dataset: 5K single + 3K per pair')
    print(f'✓ Windows multiprocessing: Fixed (num_workers=0)')
    print('='*80)
    
    # Set random seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    # Load dataset
    print('='*80)
    print('Loading Unified Dataset (Single + Two-Object)')
    print('='*80)
    
    # Fix for Windows multiprocessing issue
    import platform
    num_workers = 0 if platform.system() == 'Windows' else 4
    
    train_loader, test_loader, dataset = create_unified_dataloaders(
        data_dir=data_dir,
        train_split=0.8,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed
    )
    
    # Create CLIP embeddings
    print('\n' + '='*80)
    print('Creating CLIP Embeddings')
    print('='*80)
    clip_embeddings, texts = create_unified_clip_embeddings(
        dataset=dataset,
        device=device
    )
    clip_dim = clip_embeddings.shape[1]
    
    # Initialize model
    print('\n' + '='*80)
    print('Initializing Model')
    print('='*80)
    model = ConditionalVAE(
        image_channels=1,
        image_size=image_size,
        latent_dim=latent_dim,
        clip_dim=clip_dim
    ).to(device)
    
    print(f'\nModel architecture:')
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total parameters: {total_params:,}')
    print(f'Trainable parameters: {trainable_params:,}')
    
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
                'categories': dataset.categories,
                'metadata': dataset.metadata,
                'model_type': 'unified'
            }, 'checkpoints/best_unified_model.pt')
            print(f'  -> Saved best model (test loss: {test_loss:.4f})')
        
        # Generate samples periodically
        if epoch % 10 == 0 or epoch == epochs:
            visualize_reconstruction(
                model, test_loader, dataset, device, clip_embeddings,
                num_samples=10,
                save_path=f'results/unified_reconstruction_epoch_{epoch}.png'
            )
            generate_conditional_samples(
                model, clip_embeddings, dataset, device,
                num_samples_per_label=8,
                max_labels=16,
                save_path=f'results/unified_generation_epoch_{epoch}.png'
            )
    
    # Plot training curves
    plot_training_curves(history)
    
    # Load best model and generate final results
    print('\n' + '='*80)
    print('Loading best model for final generation...')
    print('='*80)
    checkpoint = torch.load('checkpoints/best_unified_model.pt')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Final visualizations
    visualize_reconstruction(model, test_loader, dataset, device, clip_embeddings,
                           num_samples=10,
                           save_path='results/unified_reconstruction_final.png')
    generate_conditional_samples(model, clip_embeddings, dataset, device,
                                num_samples_per_label=10,
                                max_labels=20,
                                save_path='results/unified_generation_final.png')
    
    print('\n' + '='*80)
    print('Training completed!')
    print('='*80)
    print('\nResults saved in:')
    print('  - checkpoints/best_unified_model.pt')
    print('  - results/unified_reconstruction_final.png')
    print('  - results/unified_generation_final.png')
    print('  - results/unified_training_curves.png')
    print(f'\nDataset: {dataset.num_single} single + {dataset.num_two} two-object = {len(dataset.sketches)} total')
    print(f'Categories: {", ".join(dataset.categories)}')
    print('\nThis model can generate BOTH single-object and two-object sketches!')


if __name__ == '__main__':
    main()

