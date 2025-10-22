# Two-Object System - Quick Reference

## 🚀 One-Command Start

```bash
# Automated pipeline (interactive)
python run_two_object_pipeline.py
```

## 📋 Step-by-Step Commands

### 1️⃣ Create Dataset
```bash
python create_two_object_dataset.py
```
**Output:** `data_two_objects/` directory with ~27,500 sketches

### 2️⃣ Train Model
```bash
python train_two_object.py
```
**Time:** 30-60 minutes on GPU  
**Output:** `checkpoints/best_multi_object_model.pt`

### 3️⃣ Generate Samples
```bash
# All pairs grid
python generate_two_object_samples.py --all_pairs

# Specific pair
python generate_two_object_samples.py --pair apple car --num_samples 10

# Interpolation
python generate_two_object_samples.py --interpolate \
    --pair1 apple car --pair2 house tree --num_steps 10
```

## 📂 File Organization

```
├── create_two_object_dataset.py    # Dataset generation
├── two_object_dataset.py           # Dataset class
├── train_two_object.py             # Training script
├── generate_two_object_samples.py  # Inference script
├── compare_single_vs_two_object.py # Comparison tool
├── run_two_object_pipeline.py      # Automated pipeline
├── README_TWO_OBJECT.md            # Full documentation
├── QUICK_REFERENCE_TWO_OBJECT.md   # This file
└── SUMMARY_TWO_OBJECT_IMPLEMENTATION.md  # Technical details
```

## ⚙️ Configuration Quick Edit

### Dataset Creation
Edit `create_two_object_dataset.py`:
```python
categories = ['apple', 'car', ...]    # Line ~215
num_samples_per_pair = 500           # Line ~220
layout = 'side_by_side'              # Line ~222
```

### Training
Edit `train_two_object.py`:
```python
batch_size = 64                      # Line ~347
epochs = 50                          # Line ~348
beta = 1.0                           # Line ~351
```

## 🎯 Common Tasks

### Generate for New Pair
```bash
python generate_two_object_samples.py --pair fish clock
```

### Generate More Samples
```bash
python generate_two_object_samples.py --pair apple car --num_samples 20
```

### Compare Models
```bash
python compare_single_vs_two_object.py
```

### Custom Output Directory
```bash
python generate_two_object_samples.py --pair house tree \
    --output_dir my_results/
```

### Long Interpolation
```bash
python generate_two_object_samples.py --interpolate \
    --pair1 apple apple --pair2 tree tree --num_steps 20
```

## 🐛 Quick Fixes

| Problem | Solution |
|---------|----------|
| Out of memory | Reduce `batch_size` to 32 or 16 |
| Training too slow | Reduce `epochs` or `num_samples_per_pair` |
| Poor quality | Increase `epochs` to 100 |
| Dataset too large | Reduce `num_samples_per_pair` to 200 |

## 📊 What to Expect

| Metric | Value |
|--------|-------|
| Dataset size | ~27,500 samples (55 pairs × 500) |
| Training time | 30-60 min on GPU |
| Model size | ~15M parameters |
| GPU memory | ~4GB |
| Disk space | ~140MB for dataset |

## 🔍 Key Files Generated

```
data_two_objects/
├── sketches.npy          # All training images
├── label_indices.npy     # Labels for each image
├── metadata.json         # Dataset info
└── samples.png           # Preview

checkpoints/
└── best_multi_object_model.pt  # Trained model

results/
├── two_object_reconstruction_final.png
├── two_object_generation_final.png
├── two_object_training_curves.png
├── comparison_single_vs_two.png
└── two_object_inference/
    └── [generated samples]
```

## 💡 Pro Tips

1. **Start Small**: Use 5 categories and 200 samples/pair for quick testing
2. **Monitor Training**: Watch the loss curves - should decrease smoothly
3. **Try Layouts**: `side_by_side` is most reliable, `random` is most diverse
4. **Use Interpolation**: Great for understanding the latent space
5. **Compare Models**: Run comparison script to see improvements

## 📞 Getting Help

1. **Full docs**: `README_TWO_OBJECT.md`
2. **Technical details**: `SUMMARY_TWO_OBJECT_IMPLEMENTATION.md`
3. **Check results**: Look at generated PNG files in `results/`
4. **Verify dataset**: Check `data_two_objects/samples.png`

## 🎨 Example Workflow

```bash
# Quick test (15 minutes)
python create_two_object_dataset.py  # 5 min
# Edit train_two_object.py: epochs=10
python train_two_object.py           # 10 min
python generate_two_object_samples.py --pair apple car

# Full production run (1 hour)
python run_two_object_pipeline.py    # Follow prompts
python compare_single_vs_two_object.py

# Experiment with generation
python generate_two_object_samples.py --all_pairs
python generate_two_object_samples.py --interpolate \
    --pair1 apple car --pair2 house tree
```

## ✅ Verification

Check everything works:
```bash
# 1. Dataset exists
ls data_two_objects/sketches.npy

# 2. Model trained
ls checkpoints/best_multi_object_model.pt

# 3. Can generate
python generate_two_object_samples.py --pair apple car
```

## 🎓 Understanding Results

Good results show:
- ✅ Clear, recognizable objects in generated sketches
- ✅ Proper spatial arrangement (side-by-side or positioned correctly)
- ✅ Diversity in generated samples (not all identical)
- ✅ Smooth interpolations between pairs
- ✅ Training loss decreasing over epochs

Poor results show:
- ❌ Blurry or unrecognizable objects
- ❌ Objects overlapping incorrectly
- ❌ All samples looking identical
- ❌ Training loss not decreasing

**If results are poor:** Train longer or increase `num_samples_per_pair`

---

**Ready?** Start with: `python run_two_object_pipeline.py` 🚀

