import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionalVAE(nn.Module):
    """
    Conditional Variational Autoencoder with CLIP text embeddings as conditioning.
    
    Architecture:
    - Encoder: q_φ(z|x,c) takes image x and CLIP embedding c, outputs μ and log(σ²)
    - Decoder: p_θ(x|z,c) takes latent z and CLIP embedding c, reconstructs image x
    """
    
    def __init__(self, image_channels=1, image_size=64, latent_dim=128, clip_dim=512):
        super(ConditionalVAE, self).__init__()
        
        self.image_channels = image_channels
        self.image_size = image_size
        self.latent_dim = latent_dim
        self.clip_dim = clip_dim
        
        # Encoder: processes image
        if image_size == 28:
            self.encoder_conv = nn.Sequential(
                # 28x28x1 -> 14x14x32
                nn.Conv2d(image_channels, 32, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                # 14x14x32 -> 7x7x64
                nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                # 7x7x64 -> 3x3x128
                nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
            )
            # Flattened size after conv layers: 3*3*128 = 1152
            self.flatten_size = 3 * 3 * 128
        elif image_size == 64:
            self.encoder_conv = nn.Sequential(
                # 64x64x1 -> 32x32x32
                nn.Conv2d(image_channels, 32, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                # 32x32x32 -> 16x16x64
                nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                # 16x16x64 -> 8x8x128
                nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                # 8x8x128 -> 4x4x256
                nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(),
            )
            # Flattened size after conv layers: 4*4*256 = 4096
            self.flatten_size = 4 * 4 * 256
        else:
            raise ValueError(f"Unsupported image size: {image_size}. Supported sizes are 28 and 64.")
        
        # CLIP embedding projection for encoder
        self.encoder_clip_proj = nn.Sequential(
            nn.Linear(clip_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256)
        )
        
        # Encoder FC layers (concatenate flattened image + projected CLIP embedding)
        self.encoder_fc = nn.Sequential(
            nn.Linear(self.flatten_size + 256, 512),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Mean and log variance
        self.fc_mu = nn.Linear(512, latent_dim)
        self.fc_logvar = nn.Linear(512, latent_dim)
        
        # Decoder: CLIP embedding projection
        self.decoder_clip_proj = nn.Sequential(
            nn.Linear(clip_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256)
        )
        
        # Decoder FC layers (concatenate z + projected CLIP embedding)
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim + 256, 512),
            nn.ReLU(),
            nn.Linear(512, self.flatten_size),
            nn.ReLU()
        )
        
        # Decoder: deconvolution layers
        if image_size == 28:
            self.decoder_conv = nn.Sequential(
                # 3x3x128 -> 7x7x64
                nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, output_padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                # 7x7x64 -> 14x14x32
                nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                # 14x14x32 -> 28x28x1
                nn.ConvTranspose2d(32, image_channels, kernel_size=4, stride=2, padding=1),
                nn.Sigmoid()  # Output in [0, 1]
            )
        elif image_size == 64:
            self.decoder_conv = nn.Sequential(
                # 4x4x256 -> 8x8x128
                nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                # 8x8x128 -> 16x16x64
                nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                # 16x16x64 -> 32x32x32
                nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                # 32x32x32 -> 64x64x1
                nn.ConvTranspose2d(32, image_channels, kernel_size=4, stride=2, padding=1),
                nn.Sigmoid()  # Output in [0, 1]
            )
        else:
            raise ValueError(f"Unsupported image size: {image_size}. Supported sizes are 28 and 64.")
    
    def encode(self, x, c):
        """
        Encoder: q_φ(z|x,c)
        Args:
            x: input image (batch_size, 1, 28, 28)
            c: CLIP text embedding (batch_size, clip_dim)
        Returns:
            mu, logvar: mean and log variance of latent distribution
        """
        # Process image through conv layers
        h = self.encoder_conv(x)  # (batch_size, 128, 3, 3)
        h = h.view(h.size(0), -1)  # (batch_size, 1152)
        
        # Process CLIP embedding
        c_proj = self.encoder_clip_proj(c)  # (batch_size, 256)
        
        # Concatenate image features and CLIP embedding
        h = torch.cat([h, c_proj], dim=1)  # (batch_size, 1152 + 256)
        h = self.encoder_fc(h)  # (batch_size, 512)
        
        # Get mean and log variance
        mu = self.fc_mu(h)  # (batch_size, latent_dim)
        logvar = self.fc_logvar(h)  # (batch_size, latent_dim)
        
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick: z = μ + σ * ε, where ε ~ N(0, I)
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z, c):
        """
        Decoder: p_θ(x|z,c)
        Args:
            z: latent vector (batch_size, latent_dim)
            c: CLIP text embedding (batch_size, clip_dim)
        Returns:
            reconstructed image (batch_size, 1, image_size, image_size)
        """
        # Process CLIP embedding
        c_proj = self.decoder_clip_proj(c)  # (batch_size, 256)
        
        # Concatenate latent vector and CLIP embedding
        h = torch.cat([z, c_proj], dim=1)  # (batch_size, latent_dim + 256)
        h = self.decoder_fc(h)  # (batch_size, flatten_size)
        
        # Reshape for deconvolution based on image size
        if self.image_size == 28:
            h = h.view(h.size(0), 128, 3, 3)  # (batch_size, 128, 3, 3)
        elif self.image_size == 64:
            h = h.view(h.size(0), 256, 4, 4)  # (batch_size, 256, 4, 4)
        
        # Deconvolution to reconstruct image
        x_recon = self.decoder_conv(h)  # (batch_size, 1, image_size, image_size)
        
        return x_recon
    
    def forward(self, x, c):
        """
        Forward pass through the cVAE
        Args:
            x: input image (batch_size, 1, image_size, image_size)
            c: CLIP text embedding (batch_size, clip_dim)
        Returns:
            x_recon: reconstructed image
            mu: mean of latent distribution
            logvar: log variance of latent distribution
        """
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z, c)
        return x_recon, mu, logvar
    
    def sample(self, c, num_samples=1, device='cuda'):
        """
        Generate samples conditioned on CLIP embeddings
        Args:
            c: CLIP text embedding (num_samples, clip_dim)
            num_samples: number of samples to generate
            device: device to use
        Returns:
            generated images (num_samples, 1, image_size, image_size)
        """
        with torch.no_grad():
            # Sample from standard normal distribution
            z = torch.randn(num_samples, self.latent_dim).to(device)
            
            # Decode with conditioning
            samples = self.decode(z, c)
            
        return samples


def vae_loss(x_recon, x, mu, logvar, beta=1.0):
    """
    VAE loss function: Reconstruction loss + KL divergence
    
    Args:
        x_recon: reconstructed image
        x: original image
        mu: mean of latent distribution
        logvar: log variance of latent distribution
        beta: weight for KL divergence (β-VAE)
    
    Returns:
        total_loss, recon_loss, kl_loss
    """
    # Reconstruction loss (Binary Cross Entropy)
    # BCE is more suitable for image generation than MSE
    recon_loss = F.binary_cross_entropy(x_recon, x, reduction='sum') / x.size(0)
    
    # KL divergence: KL(q(z|x,c) || p(z)) where p(z) = N(0, I)
    # KL = -0.5 * sum(1 + log(σ²) - μ² - σ²)
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    
    # Total loss
    total_loss = recon_loss + beta * kl_loss
    
    return total_loss, recon_loss, kl_loss

