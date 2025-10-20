"""
Example script demonstrating how to generate sketches from custom prompts.
This shows different ways to use the custom prompt generation functionality.
"""

import subprocess
import os
import time


def run_command(cmd, description):
    """Run a command and print the result"""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*60}")
    
    start_time = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    end_time = time.time()
    
    print(f"Exit code: {result.returncode}")
    print(f"Time taken: {end_time - start_time:.2f} seconds")
    
    if result.stdout:
        print("Output:")
        print(result.stdout)
    
    if result.stderr:
        print("Errors:")
        print(result.stderr)
    
    return result.returncode == 0


def main():
    """Demonstrate different ways to generate custom sketches"""
    
    print("Custom Prompt Sketch Generation Examples")
    print("=" * 50)
    
    # Create output directory
    os.makedirs("results/custom_sketches", exist_ok=True)
    
    # Example 1: Basic single sketch generation
    print("\n1. Basic single sketch generation")
    success = run_command([
        "python", "generate_custom_sketch.py",
        "--prompt", "a sketch of a house",
        "--output", "results/custom_sketches/example_house.png"
    ], "Generate a house sketch")
    
    if not success:
        print("❌ Failed to generate house sketch")
        return
    
    # Example 2: Multiple samples
    print("\n2. Multiple samples generation")
    success = run_command([
        "python", "generate_custom_sketch.py", 
        "--prompt", "a drawing of a car",
        "--num_samples", "4",
        "--output", "results/custom_sketches/example_car_multiple.png"
    ], "Generate multiple car sketches")
    
    if not success:
        print("❌ Failed to generate car sketches")
        return
    
    # Example 3: Different prompt styles
    prompts = [
        "a sketch of a tree",
        "a simple drawing of a tree", 
        "a basic tree sketch",
        "a line drawing of a tree"
    ]
    
    print("\n3. Different prompt styles for the same object")
    for i, prompt in enumerate(prompts):
        output_file = f"results/custom_sketches/tree_style_{i+1}.png"
        success = run_command([
            "python", "generate_custom_sketch.py",
            "--prompt", prompt,
            "--output", output_file,
            "--no_display"
        ], f"Generate tree with style: '{prompt}'")
        
        if not success:
            print(f"❌ Failed to generate tree with style: {prompt}")
    
    # Example 4: Using existing test_prompts.py with custom prompts
    print("\n4. Using test_prompts.py with custom prompts")
    success = run_command([
        "python", "test_prompts.py",
        "--custom_prompts", "a sketch of an apple", "a drawing of an apple", "apple",
        "--num_samples", "3",
        "--output_dir", "results/custom_sketches"
    ], "Test different apple prompt variations")
    
    if not success:
        print("❌ Failed to test apple prompt variations")
    
    # Example 5: Creative prompts
    creative_prompts = [
        "a sketch of a star",
        "a drawing of a clock", 
        "a sketch of a fish",
        "a drawing of a cloud"
    ]
    
    print("\n5. Creative prompts")
    for prompt in creative_prompts:
        safe_name = prompt.replace(" ", "_").replace("a_", "").replace("of_", "")
        output_file = f"results/custom_sketches/{safe_name}.png"
        success = run_command([
            "python", "generate_custom_sketch.py",
            "--prompt", prompt,
            "--output", output_file,
            "--no_display"
        ], f"Generate: {prompt}")
        
        if not success:
            print(f"❌ Failed to generate: {prompt}")
    
    print(f"\n{'='*60}")
    print("Examples completed!")
    print("Check the 'results/custom_sketches/' directory for generated images.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()


