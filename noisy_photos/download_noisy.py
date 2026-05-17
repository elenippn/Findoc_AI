import os
from pathlib import Path
from datasets import load_dataset
from PIL import Image

def main():
    dataset_name = "naver-clova-ix/cord-v2"
    target_dir = Path(__file__).parent
    
    print(f"Loading dataset '{dataset_name}' via Hugging Face library...")
    try:
        # We use streaming=True to avoid downloading the entire huge dataset into cache first
        # We only want the first 100 images
        ds = load_dataset(dataset_name, split="train", streaming=True)
        
        print("Starting download and extraction...")
        count = 0
        limit = 100
        
        for i, example in enumerate(ds):
            if i >= limit:
                break
                
            filename = f"noisy_{i:03d}.jpg"
            filepath = target_dir / filename
            
            # example['image'] is a PIL Image object when using the datasets library
            image = example.get("image")
            
            if image:
                try:
                    print(f"[{i+1}/{limit}] Saving {filename}...")
                    # Convert to RGB if necessary (to ensure it saves as JPEG)
                    if image.mode != 'RGB':
                        image = image.convert('RGB')
                    image.save(filepath, "JPEG")
                    count += 1
                except Exception as e:
                    print(f"  Failed to save {filename}: {e}")
            else:
                print(f"  Row {i} has no image data.")
                
        print(f"\nSuccessfully saved {count} images to {target_dir}")

    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("\nTip: If you get a 'Connection Error', try running 'pip install datasets' first.")

if __name__ == "__main__":
    main()
