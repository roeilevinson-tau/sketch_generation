# Unified Sketch Generation System 🎨

A **single unified CVAE model** that can generate **BOTH single-object AND two-object sketches** from text prompts!

## 🌟 Key Feature

Unlike the separate models (`best_model.pt` for single, `best_multi_object_model.pt` for pairs), the unified model (`best_unified_model.pt`) can generate:
- ✅ Single objects: "a sketch of a house"
- ✅ Two different objects: "a sketch of a house and a car"
- ✅ Two same objects: "a sketch of two houses"

**All from the same model!**

## 📁 New Files

- **`create_unified_dataset.py`** - Creates dataset with both single and two-object sketches
- **`unified_dataset.py`** - PyTorch Dataset class for unified data
- **`train_unified.py`** - Training script for unified model
- **`generate_unified.py`** - Generation script with flexible prompts

## 🚀 Quick Start

### Step 1: Create Unified Dataset

```bash
python create_unified_dataset.py
```

This creates `data_unified/` with:
- **10,000 single-object samples** (1,000 per category × 10 categories)
- **27,500 two-object samples** (500 per pair × 55 pairs)
- **Total: 37,500 training samples**

**Configuration** (edit in script):
```python
num_single_samples = 1000   # Per category
num_two_samples = 500       # Per pair
categories = ['apple', 'car', 'carrot', 'clock', 'cloud', 
              'fish', 'house', 'rabbit', 'star', 'tree']
```

### Step 2: Train Unified Model

```bash
python train_unified.py
```

- **Training time**: ~45-75 minutes on GPU
- **Dataset**: 37,500 samples (mix of single and pairs)
- **Epochs**: 50 (configurable)
- **Output**: `checkpoints/best_unified_model.pt`

### Step 3: Generate Sketches

```bash
# Single object
python generate_unified.py --prompt "a sketch of a house" --num_samples 10

# Two different objects
python generate_unified.py --prompt "a sketch of a house and a car" --num_samples 10

# Two same objects
python generate_unified.py --prompt "a sketch of two houses" --num_samples 10

# Comparison grid
python generate_unified.py --compare

# Interactive mode (shows examples)
python generate_unified.py
```

## 💡 Why Unified Model?

### Previous Approach (2 models):
```
Single objects  → best_model.pt → "a sketch of a house"
Two objects     → best_multi_object_model.pt → "a house and a car"
```
❌ Need to load different models  
❌ Inconsistent style between models  
❌ More storage (2 checkpoints)

### Unified Approach (1 model):
```
Single + Two  → best_unified_model.pt → ANY prompt!
```
✅ One model for everything  
✅ Consistent style  
✅ Seamless transitions  
✅ Better generalization

## 📊 Dataset Structure

The unified dataset combines both types:

```
data_unified/
├── sketches.npy          # Shape: (37500, 64, 64)
├── label_indices.npy     # Label index for each sample
├── sketch_types.npy      # 0=single, 1=two-object
├── metadata.json         # Full configuration
└── samples.png           # Preview (2 rows: single + two)
```

### Sample Distribution:

| Type | Count | Example |
|------|-------|---------|
| Single objects | 10,000 | apple, car, house... |
| Two-object pairs | 27,500 | apple+car, house+tree... |
| **Total** | **37,500** | |

## 🎯 Generation Examples

### Basic Usage:

```bash
# Single objects
python generate_unified.py --prompt "a sketch of an apple"
python generate_unified.py --prompt "a sketch of a car"
python generate_unified.py --prompt "a sketch of a tree"

# Two different objects
python generate_unified.py --prompt "a sketch of an apple and a car"
python generate_unified.py --prompt "a sketch of a house and a tree"
python generate_unified.py --prompt "a sketch of a fish and a star"

# Two same objects
python generate_unified.py --prompt "a sketch of two apples"
python generate_unified.py --prompt "a sketch of two cars"
python generate_unified.py --prompt "a sketch of two houses"
```

### Advanced Usage:

```bash
# Generate many samples
python generate_unified.py --prompt "a sketch of a house" --num_samples 20

# Comparison grid (multiple prompts at once)
python generate_unified.py --compare

# Custom output directory
python generate_unified.py --prompt "a sketch of a car" \
    --output_dir my_results/ --num_samples 15
```

## 🏗️ Architecture

The unified model uses the same `ConditionalVAE` architecture but is trained on **mixed data**:

```
Training Data:
┌─────────────────────────────────────────┐
│ Single Objects (10K samples)            │
│ - apple, car, house, tree, etc.         │
│ - Centered in 64×64 canvas              │
│ - CLIP: "a sketch of a {object}"        │
├─────────────────────────────────────────┤
│ Two Objects (27.5K samples)             │
│ - apple+car, house+tree, fish+clock...  │
│ - Side-by-side in 64×64 canvas          │
│ - CLIP: "a sketch of a {obj1} and {obj2}"│
└─────────────────────────────────────────┘
         ↓
    Unified CVAE (128-dim latent)
         ↓
   Can generate BOTH types!
```

### CLIP Conditioning:

The model learns to differentiate through text embeddings:
- **"a sketch of a house"** → Single centered house
- **"a sketch of two houses"** → Two houses side-by-side
- **"a sketch of a house and a car"** → House + car

## 📈 Training Details

### Default Hyperparameters:

```python
batch_size = 64
epochs = 50
learning_rate = 1e-3
latent_dim = 128
beta = 1.0
image_size = 64
```

### Loss Function:

```
Total Loss = BCE(reconstruction) + β × KL(latent || N(0,I))
```

The model learns to:
1. Reconstruct both single and two-object sketches accurately
2. Condition on CLIP embeddings to understand "one" vs "two" objects
3. Maintain a regularized latent space

### Expected Performance:

After 50 epochs:
- **Reconstruction quality**: High fidelity for both types
- **Single objects**: Centered, clear
- **Two objects**: Properly spaced, distinct
- **Test loss**: ~55-75 (depends on dataset size)

## 🎨 Comparison with Specialized Models

| Feature | Single Model | Two-Object Model | **Unified Model** |
|---------|--------------|------------------|-------------------|
| Single objects | ✅ Excellent | ❌ No | ✅ Excellent |
| Two objects | ❌ No | ✅ Excellent | ✅ Excellent |
| Model switching | ❌ Required | ❌ Required | ✅ Not needed |
| Consistency | - | - | ✅ Same style |
| Storage | 60MB × 2 | 60MB × 2 | 60MB × 1 |
| Training time | ~45 min | ~60 min | ~60 min |

## 🔧 Customization

### Adjust Dataset Balance:

Edit `create_unified_dataset.py`:
```python
# More single objects
num_single_samples = 2000  # Default: 1000

# More two-object pairs  
num_two_samples = 1000     # Default: 500

# Change layout
layout = 'random'  # Options: 'side_by_side', 'random', 'overlap'
```

### Adjust Training:

Edit `train_unified.py`:
```python
epochs = 100       # Train longer
batch_size = 32    # Reduce for less memory
beta = 0.8         # Lower β = better reconstruction
```

### Add More Categories:

Edit `create_unified_dataset.py`:
```python
categories = ['apple', 'car', 'house', 'tree', 
              'new_object1', 'new_object2']
```

Then re-run dataset creation and training.

## 📊 Results Interpretation

### Good Results:
- ✅ Single objects are centered and clear
- ✅ Two objects are properly separated
- ✅ Consistent style across both types
- ✅ Diverse samples for same prompt
- ✅ Smooth reconstruction

### If Results Are Poor:
- ❌ Objects are blurry → Train longer or reduce β
- ❌ Two objects overlap too much → Adjust layout in dataset
- ❌ Inconsistent between types → Check dataset balance
- ❌ All samples identical → Increase latent_dim or check KL loss

## 🚀 Quick Commands Reference

```bash
# Create dataset
python create_unified_dataset.py

# Train model
python train_unified.py

# Generate single object
python generate_unified.py --prompt "a sketch of a house"

# Generate two objects
python generate_unified.py --prompt "a sketch of a house and a car"

# Generate comparison
python generate_unified.py --compare

# Batch generation
for obj in "apple" "car" "house" "tree"; do
    python generate_unified.py --prompt "a sketch of a $obj" --num_samples 10
done
```

## 📁 Output Files

After training:

```
checkpoints/
└── best_unified_model.pt           # Trained model (~60MB)

results/
├── unified_reconstruction_final.png  # Reconstruction quality
├── unified_generation_final.png      # Generated samples
├── unified_training_curves.png       # Loss curves
└── unified_inference/
    ├── comparison_grid.png           # Multi-prompt comparison
    ├── house.png                     # Single house samples
    ├── house_and_car.png             # Two-object samples
    └── ...
```

## 💻 System Requirements

- **GPU Memory**: ~4-6GB
- **Disk Space**: ~200MB (dataset + model)
- **Training Time**: 45-75 minutes on RTX 3080
- **Inference Time**: <1 second per 10 samples

## 🐛 Troubleshooting

### Out of Memory
```python
# In train_unified.py
batch_size = 32  # or 16
```

### Training Too Slow
```python
# In create_unified_dataset.py
num_single_samples = 500   # Reduce from 1000
num_two_samples = 250      # Reduce from 500
```

### Poor Single Object Quality
- Increase `num_single_samples` in dataset
- Check that single objects are properly centered

### Poor Two-Object Quality
- Increase `num_two_samples` in dataset
- Try different `layout` strategies

## 📚 Comparison Scripts

Create comparison visualizations:

```bash
# Compare all three models (if you have them)
python compare_all_models.py

# Compare single vs unified
python compare_models.py --model1 checkpoints/best_model.pt \
                        --model2 checkpoints/best_unified_model.pt
```

## 🎓 Key Insights

### Why This Works:

1. **CLIP Understanding**: CLIP embeddings naturally encode the difference between "a house" and "two houses"
2. **Shared Architecture**: Same decoder can handle both by learning from varied conditioning
3. **Mixed Training**: Model learns to generate based on semantic content, not just fixed patterns
4. **Flexible Conditioning**: CLIP space is continuous, allowing novel combinations

### Benefits Over Separate Models:

- **Consistency**: Same latent space and decoder style
- **Efficiency**: One model to load and manage
- **Generalization**: Better at handling variations
- **Interpolation**: Can smoothly transition between single and multi-object

## 🔮 Future Extensions

1. **Three+ Objects**: Extend to 3, 4, or more objects per sketch
2. **Spatial Control**: "apple on the left, car on the right"
3. **Size Control**: "big house, small car"
4. **Style Control**: "simple apple, detailed car"
5. **Interactive Editing**: Modify existing sketches
6. **Real-time Generation**: Optimize for speed

## ✅ Verification Checklist

- [ ] Dataset created successfully (`data_unified/samples.png` looks good)
- [ ] Training completed without errors
- [ ] Test loss decreased over epochs
- [ ] Can generate single objects clearly
- [ ] Can generate two objects with proper spacing
- [ ] Comparison grid shows variety
- [ ] Results are consistent in style

## 🎉 Success Criteria

Your unified model is working well if:
1. ✅ Single objects are centered and clear
2. ✅ Two objects are properly positioned
3. ✅ Model responds correctly to different prompts
4. ✅ Generated samples show diversity
5. ✅ Training loss converged smoothly

---

**Ready to start?** Run:
```bash
python create_unified_dataset.py
python train_unified.py  
python generate_unified.py --compare
```

**Questions?** Check the main documentation or compare with specialized models to see the difference!

🎨 **Enjoy your unified sketch generator!** ✨

