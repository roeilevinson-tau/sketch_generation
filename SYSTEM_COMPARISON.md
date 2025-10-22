# Complete System Comparison Guide

You now have **THREE complete sketch generation systems**. This guide helps you choose the right one.

## 📊 Quick Comparison Table

| Feature | Single-Object | Two-Object | **Unified** |
|---------|--------------|------------|-------------|
| **Can generate single objects** | ✅ | ❌ | ✅ |
| **Can generate two objects** | ❌ | ✅ | ✅ |
| **Model files needed** | 1 | 1 | 1 |
| **Total storage** | 60 MB | 60 MB | 60 MB |
| **Training time** | ~45 min | ~60 min | ~60 min |
| **Dataset size** | 10K | 27.5K | 37.5K |
| **Style consistency** | N/A | N/A | ✅ Best |
| **Flexibility** | ⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| **Use case** | Only singles | Only pairs | **Everything** |

## 🎯 Which System Should You Use?

### Use **UNIFIED** Model (Recommended!) 🌟

✅ **Best for most users**
- You want both single AND two-object generation
- You want one model to manage
- You want consistent style across types
- You want maximum flexibility

**Quick start:**
```bash
python run_unified_pipeline.py
```

---

### Use **Single-Object** Model

✅ **Best when:**
- You ONLY need single objects
- You want fastest training (~45 min)
- You have limited data/storage
- You already have this model trained

**Quick start:**
```bash
python train.py
python generate_custom_sketch.py --prompt "a sketch of a house"
```

---

### Use **Two-Object** Model

✅ **Best when:**
- You ONLY need two-object combinations
- You want maximum specialization for pairs
- You're doing research on multi-object generation
- You already have this model trained

**Quick start:**
```bash
python create_two_object_dataset.py
python train_two_object.py
python generate_two_object_samples.py --pair house car
```

## 🔍 Detailed Comparison

### 1. Single-Object System

**Files:**
- `train.py`
- `generate_samples.py`
- `generate_custom_sketch.py`
- `quickdraw_dataset.py`

**Checkpoint:** `checkpoints/best_model.pt`

**Capabilities:**
```bash
# ✅ Can do
python generate_custom_sketch.py --prompt "a sketch of a house"
python generate_custom_sketch.py --prompt "a sketch of a car"

# ❌ Cannot do
python generate_custom_sketch.py --prompt "a sketch of a house and a car"
```

**Pros:**
- ✅ Fast training (~45 min)
- ✅ Excellent single-object quality
- ✅ Smaller dataset (10K samples)
- ✅ Simple and focused

**Cons:**
- ❌ Cannot generate multiple objects
- ❌ Limited to one object per sketch

---

### 2. Two-Object System

**Files:**
- `create_two_object_dataset.py`
- `two_object_dataset.py`
- `train_two_object.py`
- `generate_two_object_samples.py`

**Checkpoint:** `checkpoints/best_multi_object_model.pt`

**Capabilities:**
```bash
# ✅ Can do
python generate_two_object_samples.py --pair house car
python generate_two_object_samples.py --pair apple tree
python generate_two_object_samples.py --pair house house  # Two houses

# ❌ Cannot do (not optimized for single objects)
# Would generate two objects even if you want one
```

**Pros:**
- ✅ Excellent two-object quality
- ✅ Specialized for multi-object
- ✅ All 55 pairs covered
- ✅ Good object separation

**Cons:**
- ❌ Cannot generate single objects well
- ❌ Less flexible than unified

---

### 3. Unified System ⭐

**Files:**
- `create_unified_dataset.py`
- `unified_dataset.py`
- `train_unified.py`
- `generate_unified.py`
- `run_unified_pipeline.py`

**Checkpoint:** `checkpoints/best_unified_model.pt`

**Capabilities:**
```bash
# ✅ Can do EVERYTHING
python generate_unified.py --prompt "a sketch of a house"
python generate_unified.py --prompt "a sketch of a house and a car"
python generate_unified.py --prompt "a sketch of two houses"
python generate_unified.py --compare  # Multiple types at once
```

**Pros:**
- ✅ One model for everything
- ✅ Maximum flexibility
- ✅ Consistent style
- ✅ Best for production use
- ✅ Seamless single ↔ two transitions

**Cons:**
- ⚠️ Larger dataset (37.5K)
- ⚠️ Longer training (~60 min vs ~45 min for single)
- ⚠️ More complex to understand initially

## 📈 Performance Comparison

### Generation Quality:

| Type | Single Model | Two Model | Unified |
|------|-------------|-----------|---------|
| Single apple | ⭐⭐⭐⭐⭐ | ❌ | ⭐⭐⭐⭐⭐ |
| Single house | ⭐⭐⭐⭐⭐ | ❌ | ⭐⭐⭐⭐⭐ |
| Apple + car | ❌ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| Two houses | ❌ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |

### Training Efficiency:

| Metric | Single | Two | Unified |
|--------|--------|-----|---------|
| Dataset creation | ~3 min | ~5 min | ~5 min |
| Training time | ~45 min | ~60 min | ~60 min |
| Total time | ~48 min | ~65 min | ~65 min |
| GPU memory | ~4 GB | ~4 GB | ~4-6 GB |

### Storage:

| Component | Single | Two | Unified |
|-----------|--------|-----|---------|
| Dataset | ~50 MB | ~140 MB | ~190 MB |
| Model | ~60 MB | ~60 MB | ~60 MB |
| **Total** | ~110 MB | ~200 MB | ~250 MB |

## 🎨 Example Outputs

### Single-Object Model:
```
Input: "a sketch of a house"
Output: [Clear, centered house sketch]

Input: "a sketch of a house and a car"
Output: [❌ Doesn't work well]
```

### Two-Object Model:
```
Input: --pair house car
Output: [House and car side-by-side]

Input: "a sketch of a house" (single)
Output: [⚠️ Not optimized, may show two houses]
```

### Unified Model:
```
Input: "a sketch of a house"
Output: [Clear, centered house sketch]

Input: "a sketch of a house and a car"
Output: [House and car side-by-side]

Input: "a sketch of two houses"
Output: [Two houses side-by-side]
```

## 🚀 Getting Started

### For Beginners → Start with Unified:

```bash
# One command pipeline
python run_unified_pipeline.py

# Or step-by-step
python create_unified_dataset.py
python train_unified.py
python generate_unified.py --compare
```

### For Specific Needs → Choose Specialized:

**Only need single objects:**
```bash
python train.py
python generate_custom_sketch.py --prompt "a house"
```

**Only need two objects:**
```bash
python create_two_object_dataset.py
python train_two_object.py
python generate_two_object_samples.py --pair house car
```

## 💡 Decision Tree

```
Do you need to generate both single AND two-object sketches?
├─ YES → Use UNIFIED system ⭐
│         Most flexible, one model for everything
│
└─ NO
   │
   ├─ Only single objects?
   │  └─ YES → Use SINGLE-OBJECT system
   │            Fastest, simplest
   │
   └─ Only two objects?
      └─ YES → Use TWO-OBJECT system
                Specialized, excellent quality
```

## 📚 Documentation Map

### For Unified System:
1. **UNIFIED_QUICK_START.md** - Start here
2. **README_UNIFIED.md** - Full guide
3. **UNIFIED_SYSTEM_SUMMARY.md** - Technical details

### For Two-Object System:
1. **QUICK_REFERENCE_TWO_OBJECT.md** - Start here
2. **README_TWO_OBJECT.md** - Full guide
3. **SUMMARY_TWO_OBJECT_IMPLEMENTATION.md** - Technical details

### For Single-Object System:
- Original files and documentation

## 🎯 Recommendations by Use Case

### Research & Development:
→ **UNIFIED** - Most flexible for experimentation

### Production Application (both types needed):
→ **UNIFIED** - One model, easy deployment

### Production Application (single only):
→ **SINGLE-OBJECT** - Optimized and lightweight

### Production Application (pairs only):
→ **TWO-OBJECT** - Specialized quality

### Learning & Teaching:
→ **UNIFIED** - Shows complete system capabilities

### Resource Constrained:
→ **SINGLE-OBJECT** - Smallest, fastest

## ⚡ Quick Command Reference

### Unified System:
```bash
# Create & train
python run_unified_pipeline.py

# Generate
python generate_unified.py --prompt "a sketch of a house"
python generate_unified.py --prompt "a sketch of a house and a car"
python generate_unified.py --compare
```

### Single-Object System:
```bash
# Train
python train.py

# Generate
python generate_custom_sketch.py --prompt "a sketch of a house"
```

### Two-Object System:
```bash
# Create & train
python create_two_object_dataset.py
python train_two_object.py

# Generate
python generate_two_object_samples.py --pair house car
python generate_two_object_samples.py --all_pairs
```

## 🏆 Final Recommendation

**For 90% of users:** Use the **UNIFIED system** 🌟

It provides:
- ✅ Everything you need in one model
- ✅ Maximum flexibility
- ✅ Consistent quality
- ✅ Easy to use
- ✅ Future-proof

Start with:
```bash
python run_unified_pipeline.py
```

Then explore:
```bash
python generate_unified.py --compare
python generate_unified.py --prompt "your custom prompt"
```

---

## 🎊 Summary

You have **three powerful systems** at your disposal:

1. **Single-Object** - Fast, focused, excellent for one object
2. **Two-Object** - Specialized, great for pairs
3. **Unified** ⭐ - Comprehensive, one model for everything

**Choose based on your needs, but when in doubt → go UNIFIED!** 🚀

Happy generating! 🎨✨

