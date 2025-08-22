#!/usr/bin/env python3
"""
Complete Chess Detection Workflow
=================================
This script combines all steps: Download COCO dataset → Process → Train Detectron2
"""

import os
import sys
import json
from chess_data_processor import ChessDataProcessor
from detectron2_chess_trainer import ChessDetectron2Trainer

def main():
    print("🏁 Chess Detection Complete Workflow")
    print("=" * 50)
    
    # Step 1: Get user input
    print("\n📝 Configuration")
    api_key = input("Enter your Roboflow API key: ").strip()
    if not api_key:
        print("❌ API key is required!")
        return
    
    project_name = input("Enter project name (default: chess-full-agdjt): ").strip() or "chess-full-agdjt"
    workspace = input("Enter workspace name (default: erdem-2bfe6): ").strip() or "erdem-2bfe6"
    version = input("Enter dataset version (default: 1): ").strip() or "1"
    version = int(version)
    
    print(f"\n🎯 Configuration:")
    print(f"   API Key: {'*' * len(api_key)}")
    print(f"   Project: {workspace}/{project_name}")
    print(f"   Version: {version}")
    
    try:
        # Initialize processor
        processor = ChessDataProcessor(api_key, project_name, workspace)
        
        # Step 2: Download COCO dataset (only if needed)
        if os.path.exists(processor.dataset_path) and len(os.listdir(processor.dataset_path)) > 0:
            print(f"\n✅ Step 1/3: Dataset already exists at {processor.dataset_path}")
            processor._display_coco_info()
        else:
            print(f"\n🔄 Step 1/3: Downloading COCO dataset...")
            if not processor.download_dataset(version=version):
                print("❌ Failed to download dataset!")
                return
            print("✅ Dataset downloaded successfully!")
        
        # Step 3: Process dataset (only if needed)
        if os.path.exists(processor.processed_path) and os.path.exists(os.path.join(processor.processed_path, "annotations", "instances_train.json")):
            print(f"\n✅ Step 2/3: Processed dataset already exists at {processor.processed_path}")
            
            # Quick check of processed data
            ann_path = os.path.join(processor.processed_path, "annotations", "instances_train.json")
            with open(ann_path, 'r') as f:
                coco_data = json.load(f)
            print(f"📊 Found {len(coco_data['images'])} processed images")
        else:
            print(f"\n🔄 Step 2/3: Processing dataset...")
            processor.examine_dataset()
            processor.check_image_orientations()
            processor.resize_images()
            processor.apply_augmentations(multiplier=3)
            print("✅ Dataset processing complete!")
        
        # Step 4: Train Detectron2 model
        print(f"\n🔄 Step 3/3: Training Detectron2 model...")
        trainer = ChessDetectron2Trainer("chess_processed")
        
        # Register datasets
        num_classes = trainer.register_datasets()
        trainer.cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
        
        print(f"🚀 Starting training with {num_classes} classes...")
        trainer.train()
        
        print("📈 Evaluating trained model...")
        trainer.evaluate_model()
        
        trainer.create_inference_script()
        print("✅ Training complete!")
        
        # Final summary
        print(f"\n🎉 Workflow Complete!")
        print("=" * 50)
        print(f"📂 Dataset: chess_dataset/ (original)")
        print(f"📂 Processed: chess_processed/ (augmented)")
        print(f"📂 Trained Model: output_chess/")
        print(f"🔧 Inference Script: chess_inference.py")
        print(f"\n🚀 Ready to detect chess pieces!")
        
    except KeyboardInterrupt:
        print("\n❌ Workflow interrupted by user")
    except Exception as e:
        print(f"\n❌ Error in workflow: {e}")
        print("Check the error above and try again")

def quick_inference_demo():
    """Quick demo of inference if model exists"""
    if not os.path.exists("output_chess/model_final.pth"):
        print("❌ No trained model found. Run the main workflow first.")
        return
    
    print("🔍 Quick Inference Demo")
    print("=" * 30)
    
    # Look for sample images
    sample_dirs = ["chess_processed/images", "chess_dataset/train", "chess_dataset/valid"]
    sample_image = None
    
    for dir_path in sample_dirs:
        if os.path.exists(dir_path):
            images = [f for f in os.listdir(dir_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            if images:
                sample_image = os.path.join(dir_path, images[0])
                break
    
    if not sample_image:
        print("❌ No sample images found for demo")
        return
    
    print(f"🖼️ Using sample image: {sample_image}")
    
    # Run inference
    try:
        import subprocess
        result = subprocess.run([
            sys.executable, "chess_inference.py", "--image", sample_image
        ], capture_output=True, text=True, timeout=60)
        
        if result.returncode == 0:
            print("✅ Inference successful!")
            print(result.stdout)
        else:
            print("❌ Inference failed:")
            print(result.stderr)
    except subprocess.TimeoutExpired:
        print("⏰ Inference timed out")
    except Exception as e:
        print(f"❌ Error running inference: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        quick_inference_demo()
    else:
        main()