import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logs
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN custom operations

import torch
from transformers import CLIPProcessor, CLIPModel
import numpy as np
import warnings
warnings.filterwarnings('ignore')


class CLIPTextEmbedder:
    """
    Extract CLIP text embeddings for conditioning the cVAE.
    Uses pre-trained CLIP model from HuggingFace.
    """
    
    def __init__(self, model_name="openai/clip-vit-base-patch32", device='cuda'):
        """
        Initialize CLIP model and processor
        Args:
            model_name: HuggingFace model name
            device: device to run the model on
        """
        self.device = device
        print(f"Loading CLIP model: {model_name}")
        self.model = CLIPModel.from_pretrained(model_name).to(device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
        
        # Freeze CLIP parameters (we only use it for embedding extraction)
        for param in self.model.parameters():
            param.requires_grad = False
    
    @torch.no_grad()
    def get_text_embeddings(self, texts):
        """
        Get CLIP text embeddings for a list of texts
        Args:
            texts: list of strings
        Returns:
            embeddings: tensor of shape (len(texts), embedding_dim)
        """
        # Tokenize texts
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Get text embeddings from CLIP
        text_features = self.model.get_text_features(**inputs)
        
        # Normalize embeddings (CLIP normalization)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return text_features
    
    def get_mnist_digit_embeddings(self, style="simple"):
        """
        Get CLIP embeddings for MNIST digits (0-9)
        Args:
            style: text style for prompts
                - "simple": "zero", "one", ..., "nine"
                - "descriptive": "a handwritten digit zero", ...
        Returns:
            embeddings: tensor of shape (10, embedding_dim)
            texts: list of text prompts used
        """
        if style == "simple":
            digit_texts = [
                "zero", "one", "two", "three", "four",
                "five", "six", "seven", "eight", "nine"
            ]
        elif style == "descriptive":
            digit_texts = [
                "a handwritten digit zero",
                "a handwritten digit one",
                "a handwritten digit two",
                "a handwritten digit three",
                "a handwritten digit four",
                "a handwritten digit five",
                "a handwritten digit six",
                "a handwritten digit seven",
                "a handwritten digit eight",
                "a handwritten digit nine"
            ]
        else:
            raise ValueError(f"Unknown style: {style}")
        
        embeddings = self.get_text_embeddings(digit_texts)
        
        return embeddings, digit_texts
    
    def get_category_embeddings(self, categories, style="descriptive"):
        """
        Get CLIP embeddings for a list of categories
        Args:
            categories: list of category names (e.g., ["apple", "car", ...])
            style: text style for prompts
                - "simple": just the category name
                - "descriptive": "a sketch of {category}"
        Returns:
            embeddings: tensor of shape (len(categories), embedding_dim)
            texts: list of text prompts used
        """
        if style == "simple":
            texts = categories
        elif style == "descriptive":
            texts = [f"a sketch of a {category}" for category in categories]
        else:
            raise ValueError(f"Unknown style: {style}")
        
        embeddings = self.get_text_embeddings(texts)
        
        return embeddings, texts
    
    @property
    def embedding_dim(self):
        """Get the dimension of CLIP text embeddings"""
        return self.model.config.projection_dim  # Usually 512 for CLIP ViT-B/32


def create_clip_embeddings_cache(device='cuda', style="descriptive", categories=None, dataset_type="mnist"):
    """
    Create and cache CLIP embeddings for categories
    Args:
        device: device to run CLIP on
        style: text style for prompts
        categories: list of category names (for QuickDraw or custom datasets)
        dataset_type: "mnist" or "quickdraw" or "custom"
    Returns:
        embeddings: tensor of shape (num_categories, 512)
        texts: list of text prompts
        embedding_dim: dimension of embeddings
    """
    embedder = CLIPTextEmbedder(device=device)
    
    if dataset_type == "mnist":
        embeddings, texts = embedder.get_mnist_digit_embeddings(style=style)
        print("\nCLIP Embeddings for MNIST digits:")
    elif dataset_type in ["quickdraw", "custom"]:
        if categories is None:
            raise ValueError("categories must be provided for QuickDraw/custom datasets")
        embeddings, texts = embedder.get_category_embeddings(categories, style=style)
        print(f"\nCLIP Embeddings for {dataset_type} categories:")
    else:
        raise ValueError(f"Unknown dataset_type: {dataset_type}")
    
    print(f"Embedding dimension: {embeddings.shape[1]}")
    print(f"Number of categories: {len(texts)}")
    print("\nText prompts:")
    for i, text in enumerate(texts):
        print(f"  {i}: '{text}'")
    
    return embeddings, texts, embedder.embedding_dim

