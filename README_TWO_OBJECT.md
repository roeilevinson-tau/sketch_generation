# Two-Object Sketch Generation with CVAE

This system extends the single-object CVAE to generate sketches containing **two objects**. The model is conditioned on CLIP embeddings of text prompts like "a sketch of an apple and a car".

## 📁 Files

- **`create_two_object_dataset.py`** - Generates synthetic 64x64 dataset by combining single objects
- **`two_object_dataset.py`** - PyTorch Dataset class for loading two-object sketches
- **`train_two_object.py`** - Training script for the two-object CVAE
- **`generate_two_object_samples.py`** - Generation script for inference

## 🚀 Quick Start

### Step 1: Create the Dataset

First, generate the synthetic two-object dataset from existing single-object sketches:

```bash
python create_two_object_dataset.py
```

This will:
- Load single-object sketches from `./data/` (e.g., apple.npy, car.npy, etc.)
- Combine them into 64x64 sketches with 2 objects
- Save the dataset to `./data_two_objects/`
- Generate all possible pairs (including same object twice)
- Create visualization samples

**Configuration** (edit in `create_two_object_dataset.py`):
```python
categories = ['apple', 'car', 'carrot', 'clock', 'cloud', 
              'fish', 'house', 'rabbit', 'star', 'tree']
num_samples_per_pair = 500  # Samples per object pair
layout = 'side_by_side'  # Options: 'side_by_side', 'random', 'overlap'
```

### Step 2: Train the Model

Train the CVAE on the two-object dataset:

```bash
python train_two_object.py
```

Training features:
- **Epochs**: 50 (configurable)
- **Batch size**: 64
- **Latent dim**: 128
- **Image size**: 64x64
- **Conditioning**: CLIP text embeddings (512-dim)
- **Automatic checkpointing**: Best model saved to `checkpoints/best_multi_object_model.pt`
- **Periodic visualization**: Reconstruction and generation every 10 epochs

**Output**:
- Model checkpoint: `checkpoints/best_multi_object_model.pt`
- Training curves: `results/two_object_training_curves.png`
- Reconstruction samples: `results/two_object_reconstruction_*.png`
- Generation samples: `results/two_object_generation_*.png`

### Step 3: Generate Samples

After training, generate new two-object sketches:

```bash
# Generate for all pairs (creates a grid)
python generate_two_object_samples.py --all_pairs

# Generate for specific pair
python generate_two_object_samples.py --pair apple car --num_samples 10

# Generate for multiple random pairs
python generate_two_object_samples.py --num_samples 10

# Interpolate between two pairs
python generate_two_object_samples.py --interpolate \
    --pair1 apple car --pair2 house tree --num_steps 10
```

## 📊 Dataset Details

### Structure

The dataset combines two 28x28 objects into a single 64x64 sketch:

```
data_two_objects/
├── sketches.npy          # Shape: (N, 64, 64), dtype: float32
├── label_indices.npy     # Shape: (N,), dtype: int64
├── metadata.json         # Dataset configuration
└── samples.png           # Visualization
```

### Layout Strategies

1. **side_by_side** (default): Objects placed next to each other with spacing
2. **random**: Objects at random positions with minimal overlap
3. **overlap**: Objects with intentional overlap in the center

### Object Pairs

With 10 categories, the system generates:
- **55 unique pairs** (combinations with replacement)
- Examples: (apple, apple), (apple, car), (apple, carrot), ..., (tree, tree)

## 🎨 Text Conditioning

The model uses CLIP embeddings with descriptive prompts:

```python
# Same objects
"a sketch of two apples"

# Different objects  
"a sketch of an apple and a car"
```

CLIP embeddings are:
- Extracted from pretrained `openai/clip-vit-base-patch32`
- 512-dimensional
- Projected to 256-dim in encoder/decoder
- Concatenated with image features (encoder) and latent vectors (decoder)

## 🏗️ Architecture

The model uses the same `ConditionalVAE` architecture as the single-object system:

```
Encoder: Image (64x64) + CLIP embedding → Latent z (128-dim)
Decoder: Latent z + CLIP embedding → Reconstructed image (64x64)
```

**Key components**:
- 4-layer convolutional encoder (64→32→16→8→4)
- 2-layer CLIP projection (512→256)
- Latent bottleneck (128-dim)
- 4-layer transposed convolutional decoder

## 📈 Training Configuration

Default hyperparameters:

```python
batch_size = 64
epochs = 50
learning_rate = 1e-3
latent_dim = 128
beta = 1.0  # β-VAE parameter
image_size = 64
```

Loss function:
```
Total Loss = Reconstruction Loss (BCE) + β × KL Divergence
```

## 🔍 Example Usage

### Generate specific pairs:

```bash
# Apple and car
python generate_two_object_samples.py --pair apple car

# Two houses
python generate_two_object_samples.py --pair house house

# Fish and star
python generate_two_object_samples.py --pair fish star
```

### Interpolation experiments:

```bash
# Interpolate from "apple+car" to "house+tree"
python generate_two_object_samples.py --interpolate \
    --pair1 apple car --pair2 house tree --num_steps 15
```

### Custom output directory:

```bash
python generate_two_object_samples.py --pair apple car \
    --num_samples 20 --output_dir my_results/
```

## 🎯 Results

After training, you should see:

1. **Reconstruction quality**: Original sketches accurately reconstructed
2. **Conditional generation**: Model generates appropriate pairs based on text prompt
3. **Diversity**: Multiple diverse samples for the same pair
4. **Interpolation**: Smooth transitions between different object pairs

## 🔧 Customization

### Add new categories:

1. Add `.npy` file to `./data/` (28x28 grayscale sketches)
2. Update `categories` list in `create_two_object_dataset.py`
3. Regenerate dataset

### Change layout strategy:

Edit `create_two_object_dataset.py`:
```python
layout = 'random'  # or 'overlap', 'side_by_side'
random_position = True
```

### Adjust training:

Edit `train_two_object.py`:
```python
epochs = 100
batch_size = 32
beta = 0.5  # Lower β = focus more on reconstruction
```

## 📊 Expected Performance

With default settings (10 categories, 500 samples per pair, 50 epochs):

- **Dataset size**: ~27,500 samples (55 pairs × 500)
- **Training time**: ~30-60 minutes on GPU
- **Model size**: ~15M parameters
- **Memory**: ~4GB GPU RAM

## 🐛 Troubleshooting

**Issue**: Out of memory during training
- Solution: Reduce `batch_size` in `train_two_object.py`

**Issue**: Dataset creation too slow
- Solution: Reduce `num_samples_per_pair` or limit `categories`

**Issue**: Poor generation quality
- Solution: Train longer (increase `epochs`), adjust `beta`, or increase dataset size

## 📝 Notes

- The model can generalize to unseen pairs (combinations not in training) using CLIP embeddings
- Higher `beta` values lead to more regularized latent space but potentially blurrier reconstructions
- The `side_by_side` layout is most reliable for clear two-object generation
- CLIP conditioning allows the model to understand semantic relationships between objects

## 🔗 Related Files

This system works alongside:
- `cvae_clip.py` - Core CVAE architecture (shared)
- `clip_embeddings.py` - CLIP embedding extraction (shared)
- `train.py` - Single-object training (reference)
- `generate_samples.py` - Single-object generation (reference)

---

**Happy generating! 🎨✨**

