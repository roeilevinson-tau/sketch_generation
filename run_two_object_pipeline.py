"""
Complete pipeline script for two-object sketch generation.
This script demonstrates the full workflow from dataset creation to sample generation.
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
    required_files = ['apple.npy', 'car.npy', 'house.npy', 'tree.npy']
    
    if not os.path.exists(data_dir):
        print(f"✗ Data directory not found: {data_dir}")
        print(f"  Please create the data directory with .npy files")
        return False
    
    missing = []
    found = []
    
    for file in required_files:
        path = os.path.join(data_dir, file)
        if os.path.exists(path):
            found.append(file)
        else:
            missing.append(file)
    
    print(f"✓ Data directory exists: {data_dir}")
    print(f"✓ Found {len(found)} required files: {', '.join(found)}")
    
    if missing:
        print(f"⚠ Missing files (optional): {', '.join(missing)}")
    
    # Check for any .npy files
    all_npy = [f for f in os.listdir(data_dir) if f.endswith('.npy')]
    print(f"✓ Total .npy files available: {len(all_npy)}")
    
    if len(all_npy) >= 2:
        print("✓ Sufficient data files for two-object generation")
        return True
    else:
        print("✗ Need at least 2 .npy files to create two-object dataset")
        return False


def main():
    """
    Main pipeline
    """
    print("\n" + "="*80)
    print("TWO-OBJECT SKETCH GENERATION PIPELINE")
    print("="*80)
    print("\nThis script will:")
    print("  1. Check prerequisites")
    print("  2. Create two-object dataset")
    print("  3. Train the CVAE model")
    print("  4. Generate sample sketches")
    print("\nNote: Training will take 30-60 minutes on GPU")
    
    # Check prerequisites
    if not check_prerequisites():
        print("\n✗ Prerequisites not met. Exiting.")
        sys.exit(1)
    
    # Ask user for confirmation
    response = input("\nDo you want to continue with the full pipeline? (y/n): ")
    if response.lower() != 'y':
        print("Pipeline cancelled by user.")
        sys.exit(0)
    
    # Step 1: Create dataset
    if not run_command("python create_two_object_dataset.py", 
                      "Creating two-object dataset"):
        print("\n✗ Failed to create dataset. Check the error messages above.")
        sys.exit(1)
    
    # Check if dataset was created
    if not os.path.exists('./data_two_objects/sketches.npy'):
        print("\n✗ Dataset creation failed - sketches.npy not found")
        sys.exit(1)
    
    # Step 2: Train model
    print("\n" + "="*80)
    print("TRAINING OPTIONS")
    print("="*80)
    print("The default training runs for 50 epochs (~30-60 minutes on GPU)")
    
    quick_train = input("Do you want a quick test run? (5 epochs, ~5 minutes) (y/n): ")
    
    if quick_train.lower() == 'y':
        print("\n⚠ Quick training mode selected (5 epochs)")
        print("  Note: Results will not be optimal with only 5 epochs")
        # For quick test, we would need to modify the script or pass arguments
        # For now, just inform the user
        print("  To use quick mode, edit train_two_object.py and set epochs=5")
        response = input("Continue with full training? (y/n): ")
        if response.lower() != 'y':
            print("Training skipped.")
            sys.exit(0)
    
    if not run_command("python train_two_object.py", 
                      "Training two-object CVAE model"):
        print("\n✗ Training failed. Check the error messages above.")
        sys.exit(1)
    
    # Check if model was trained
    if not os.path.exists('./checkpoints/best_multi_object_model.pt'):
        print("\n✗ Training failed - model checkpoint not found")
        sys.exit(1)
    
    # Step 3: Generate samples
    print("\n" + "="*80)
    print("GENERATION OPTIONS")
    print("="*80)
    print("1. Generate grid for all pairs")
    print("2. Generate samples for specific pairs")
    print("3. Generate interpolation between pairs")
    print("4. All of the above")
    
    gen_option = input("Select option (1-4) [default: 1]: ").strip() or "1"
    
    if gen_option in ['1', '4']:
        run_command("python generate_two_object_samples.py --all_pairs",
                   "Generating grid for all pairs")
    
    if gen_option in ['2', '4']:
        run_command("python generate_two_object_samples.py --pair apple car --num_samples 10",
                   "Generating samples for apple + car")
        run_command("python generate_two_object_samples.py --pair house tree --num_samples 10",
                   "Generating samples for house + tree")
    
    if gen_option in ['3', '4']:
        run_command("python generate_two_object_samples.py --interpolate "
                   "--pair1 apple car --pair2 house tree --num_steps 10",
                   "Generating interpolation")
    
    # Summary
    print("\n" + "="*80)
    print("PIPELINE COMPLETED!")
    print("="*80)
    print("\nGenerated files:")
    print("  📁 Dataset:")
    print("     - ./data_two_objects/")
    print("  📁 Model:")
    print("     - ./checkpoints/best_multi_object_model.pt")
    print("  📁 Results:")
    print("     - ./results/two_object_reconstruction_final.png")
    print("     - ./results/two_object_generation_final.png")
    print("     - ./results/two_object_training_curves.png")
    print("     - ./results/two_object_inference/")
    print("\nNext steps:")
    print("  - Check the results in ./results/")
    print("  - Generate more samples with: python generate_two_object_samples.py")
    print("  - Read README_TWO_OBJECT.md for more options")
    print("\nEnjoy your two-object sketch generator! 🎨✨")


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

