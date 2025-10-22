# Unified Model - Quick Start Guide

## 🎯 One Model, Everything

The unified model generates **both single AND two-object sketches** from text prompts.

## 🚀 Three-Step Setup

```bash
# 1. Create dataset (~5 minutes)
python create_unified_dataset.py

# 2. Train model (~60 minutes on GPU)
python train_unified.py

# 3. Generate samples (instant)
python generate_unified.py --compare
```

## 💻 Common Commands

### Generate Single Objects:
```bash
python generate_unified.py --prompt "a sketch of a house"
python generate_unified.py --prompt "a sketch of a car"
python generate_unified.py --prompt "a sketch of an apple"
```

### Generate Two Objects:
```bash
python generate_unified.py --prompt "a sketch of a house and a car"
python generate_unified.py --prompt "a sketch of an apple and a tree"
python generate_unified.py --prompt "a sketch of two houses"
```

### Generate Comparison Grid:
```bash
python generate_unified.py --compare
```

### Generate Many Samples:
```bash
python generate_unified.py --prompt "a sketch of a house" --num_samples 20
```

## 📊 What Gets Created

```
data_unified/
├── sketches.npy       # 37,500 training images
├── label_indices.npy  # Labels
├── sketch_types.npy   # 0=single, 1=two
├── metadata.json      # Config
└── samples.png        # Preview

checkpoints/
└── best_unified_model.pt  # Trained model (60MB)

results/
├── unified_reconstruction_final.png
├── unified_generation_final.png
├── unified_training_curves.png
└── unified_inference/
    └── [generated samples]
```

## 🎨 Example Prompts

### Single Objects (10 categories):
- "a sketch of a house"
- "a sketch of a car"
- "a sketch of an apple"
- "a sketch of a tree"
- "a sketch of a fish"
- "a sketch of a star"
- "a sketch of a clock"
- "a sketch of a cloud"
- "a sketch of a rabbit"
- "a sketch of a carrot"

### Two Different Objects (55 pairs):
- "a sketch of a house and a car"
- "a sketch of an apple and a tree"
- "a sketch of a fish and a clock"
- "a sketch of a star and a cloud"
- "a sketch of a rabbit and a carrot"

### Two Same Objects:
- "a sketch of two houses"
- "a sketch of two cars"
- "a sketch of two apples"
- "a sketch of two trees"

## ⚙️ Configuration

### Dataset (create_unified_dataset.py):
```python
num_single_samples = 1000   # Per category (line ~297)
num_two_samples = 500       # Per pair (line ~298)
categories = [...]          # Line ~293
```

### Training (train_unified.py):
```python
batch_size = 64    # Line ~353
epochs = 50        # Line ~354
beta = 1.0         # Line ~357
```

## 📈 Expected Results

| Metric | Value |
|--------|-------|
| Dataset size | 37,500 samples |
| Single objects | 10,000 (27%) |
| Two objects | 27,500 (73%) |
| Training time | 45-75 min (GPU) |
| Model size | ~60 MB |
| GPU memory | ~4-6 GB |

## 🔍 Quick Verification

```bash
# 1. Check dataset exists
ls data_unified/sketches.npy

# 2. Check model trained
ls checkpoints/best_unified_model.pt

# 3. Generate test samples
python generate_unified.py --prompt "a sketch of a house"
python generate_unified.py --prompt "a sketch of a house and a car"
```

## 🆚 vs. Separate Models

| Feature | Separate Models | Unified Model |
|---------|----------------|---------------|
| Files | 2 checkpoints | 1 checkpoint |
| Single objects | best_model.pt | ✅ Same model |
| Two objects | best_multi_object_model.pt | ✅ Same model |
| Consistency | Different styles | ✅ Same style |
| Storage | 120 MB | 60 MB |

## 🎯 Use Cases

**Use Unified Model When:**
- ✅ You want single AND two-object generation
- ✅ You want consistent style across types
- ✅ You want one model to manage
- ✅ You want smooth interpolation between types

**Use Separate Models When:**
- ⚠️ You only need single OR two objects (not both)
- ⚠️ You want maximum specialization
- ⚠️ You already have trained separate models

## 🐛 Quick Fixes

| Problem | Solution |
|---------|----------|
| Out of memory | `batch_size = 32` in train_unified.py |
| Training slow | Reduce samples in create_unified_dataset.py |
| Poor single quality | Increase `num_single_samples` |
| Poor two quality | Increase `num_two_samples` |
| Blurry results | Train longer or reduce `beta` |

## 💡 Pro Tips

1. **Start Small**: Test with fewer samples first
   ```python
   num_single_samples = 500
   num_two_samples = 250
   epochs = 20
   ```

2. **Check Dataset**: Always inspect `data_unified/samples.png` before training

3. **Monitor Training**: Watch the loss curves - should decrease smoothly

4. **Test Both Types**: After training, generate both single and two-object samples

5. **Compare**: Use `--compare` flag to see multiple prompts at once

## 🎬 Complete Workflow

```bash
# Step 1: Create dataset
python create_unified_dataset.py
# Output: data_unified/ created with 37,500 samples

# Step 2: Train model  
python train_unified.py
# Output: checkpoints/best_unified_model.pt saved

# Step 3: Generate samples
python generate_unified.py --compare
# Output: results/unified_inference/comparison_grid.png

# Step 4: Test custom prompts
python generate_unified.py --prompt "a sketch of a house"
python generate_unified.py --prompt "a sketch of a house and a car"
python generate_unified.py --prompt "a sketch of two houses"

# Step 5: Generate batch
for obj in "apple" "car" "house" "tree"; do
    python generate_unified.py --prompt "a sketch of a $obj" --num_samples 10
done
```

## 📞 Need Help?

- **Full docs**: `README_UNIFIED.md`
- **Compare with separate models**: `README_TWO_OBJECT.md`
- **Single-object docs**: `README_TWO_OBJECT.md`
- **Check samples**: Look at generated PNG files

---

**Ready?** Start with:
```bash
python create_unified_dataset.py
```

Then train and generate! 🚀✨

