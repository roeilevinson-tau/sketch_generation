"""
Complete automated pipeline for the unified sketch generation system.
Runs dataset creation, training, and sample generation.
"""

import os
import sys
import subprocess


def run_command(cmd, description):
    """
    Run a command and handle errors
    """
    print("\n" + "="*80)
    print(f"STEP: {description}")
    print("="*80)
    print(f"Running: {cmd}\n")
    
    try:
        result = subprocess.run(cmd, shell=True, check=True, text=True)
        print(f"\n✓ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Error in {description}")
        print(f"Error code: {e.returncode}")
        return False


def check_prerequisites():
    """
    Check if required data files exist
    """
    print("\n" + "="*80)
    print("CHECKING PREREQUISITES")
    print("="*80)
    
    data_dir = './data'
    
    if not os.path.exists(data_dir):
        print(f"✗ Data directory not found: {data_dir}")
        return False
    
    # Check for .npy files
    npy_files = [f for f in os.listdir(data_dir) if f.endswith('.npy')]
    
    if len(npy_files) < 2:
        print(f"✗ Need at least 2 .npy files, found {len(npy_files)}")
        return False
    
    print(f"✓ Data directory exists: {data_dir}")
    print(f"✓ Found {len(npy_files)} .npy files")
    print(f"  Files: {', '.join(npy_files[:10])}")
    if len(npy_files) > 10:
        print(f"  ... and {len(npy_files) - 10} more")
    
    return True


def main():
    """
    Main pipeline
    """
    print("\n" + "="*80)
    print("UNIFIED SKETCH GENERATION PIPELINE")
    print("="*80)
    print("\nThis pipeline creates a UNIFIED model that can generate:")
    print("  ✓ Single objects: 'a sketch of a house'")
    print("  ✓ Two objects: 'a sketch of a house and a car'")
    print("  ✓ Two same objects: 'a sketch of two houses'")
    print("\nSteps:")
    print("  1. Create unified dataset (single + two-object)")
    print("  2. Train unified CVAE model")
    print("  3. Generate sample sketches")
    print("\nEstimated time: ~70-80 minutes")
    
    # Check prerequisites
    if not check_prerequisites():
        print("\n✗ Prerequisites not met. Exiting.")
        sys.exit(1)
    
    # Ask user for confirmation
    response = input("\nDo you want to continue with the pipeline? (y/n): ")
    if response.lower() != 'y':
        print("Pipeline cancelled by user.")
        sys.exit(0)
    
    # Step 1: Create unified dataset
    if not run_command("python create_unified_dataset.py", 
                      "Creating unified dataset (single + two-object)"):
        print("\n✗ Failed to create dataset.")
        sys.exit(1)
    
    # Check if dataset was created
    if not os.path.exists('./data_unified/sketches.npy'):
        print("\n✗ Dataset creation failed - sketches.npy not found")
        sys.exit(1)
    
    print("\n" + "="*80)
    print("Dataset Statistics")
    print("="*80)
    import json
    try:
        with open('./data_unified/metadata.json', 'r') as f:
            metadata = json.load(f)
        print(f"  - Total samples: {metadata['num_samples']:,}")
        print(f"  - Single-object samples: {metadata['num_single_samples']:,}")
        print(f"  - Two-object samples: {metadata['num_two_samples']:,}")
        print(f"  - Categories: {', '.join(metadata['categories'])}")
    except:
        print("  - Could not load metadata")
    
    # Step 2: Train model
    print("\n" + "="*80)
    print("TRAINING")
    print("="*80)
    print("Training will take 45-75 minutes on GPU")
    print("The model will learn to generate BOTH single and two-object sketches")
    
    proceed = input("\nStart training now? (y/n): ")
    if proceed.lower() != 'y':
        print("\nTraining skipped. You can train later with:")
        print("  python train_unified.py")
        sys.exit(0)
    
    if not run_command("python train_unified.py", 
                      "Training unified CVAE model"):
        print("\n✗ Training failed.")
        sys.exit(1)
    
    # Check if model was trained
    if not os.path.exists('./checkpoints/best_unified_model.pt'):
        print("\n✗ Training failed - model checkpoint not found")
        sys.exit(1)
    
    # Step 3: Generate samples
    print("\n" + "="*80)
    print("GENERATION")
    print("="*80)
    print("Now generating sample sketches to test the model")
    
    # Generate comparison grid
    run_command("python generate_unified.py --compare",
               "Generating comparison grid")
    
    # Generate specific examples
    print("\nGenerating example single objects...")
    run_command("python generate_unified.py --prompt \"a sketch of a house\" --num_samples 10",
               "Single object: house")
    
    print("\nGenerating example two objects...")
    run_command("python generate_unified.py --prompt \"a sketch of a house and a car\" --num_samples 10",
               "Two objects: house and car")
    
    print("\nGenerating two same objects...")
    run_command("python generate_unified.py --prompt \"a sketch of two houses\" --num_samples 10",
               "Two same objects: two houses")
    
    # Summary
    print("\n" + "="*80)
    print("PIPELINE COMPLETED!")
    print("="*80)
    print("\n🎉 Your unified model is ready!")
    print("\nGenerated files:")
    print("  📊 Dataset:")
    print("     - ./data_unified/sketches.npy")
    print("     - ./data_unified/samples.png (preview)")
    print("  🤖 Model:")
    print("     - ./checkpoints/best_unified_model.pt")
    print("  🎨 Results:")
    print("     - ./results/unified_reconstruction_final.png")
    print("     - ./results/unified_generation_final.png")
    print("     - ./results/unified_training_curves.png")
    print("     - ./results/unified_inference/")
    print("\n✨ What you can do now:")
    print("\n1. Generate single objects:")
    print('   python generate_unified.py --prompt "a sketch of a house"')
    print("\n2. Generate two objects:")
    print('   python generate_unified.py --prompt "a sketch of a house and a car"')
    print("\n3. Generate two same objects:")
    print('   python generate_unified.py --prompt "a sketch of two houses"')
    print("\n4. Generate comparison grid:")
    print('   python generate_unified.py --compare')
    print("\n5. Batch generate:")
    print('   for obj in "apple" "car" "house" "tree"; do')
    print('       python generate_unified.py --prompt "a sketch of a $obj"')
    print('   done')
    print("\n📖 Documentation:")
    print("   - Quick start: UNIFIED_QUICK_START.md")
    print("   - Full guide: README_UNIFIED.md")
    print("   - Technical: UNIFIED_SYSTEM_SUMMARY.md")
    print("\n🎊 Enjoy your unified sketch generator!")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

