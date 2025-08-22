import os
import cv2
import json
import numpy as np
from PIL import Image
import albumentations as A
from roboflow import Roboflow
import shutil
from pathlib import Path

class ChessDataProcessor:
    def __init__(self, api_key, project_name="chess-full-agdjt", workspace="erdem-2bfe6"):
        self.rf = Roboflow(api_key=api_key)
        self.workspace = workspace
        self.project_name = project_name
        self.target_size = (640, 640)
        self.dataset_path = "chess_dataset"
        self.processed_path = "chess_processed"
        
        # Expected chess piece classes (6 white + 6 black)
        self.expected_classes = [
            'white_pawn', 'white_rook', 'white_knight', 'white_bishop', 'white_queen', 'white_king',
            'black_pawn', 'black_rook', 'black_knight', 'black_bishop', 'black_queen', 'black_king'
        ]
        
    def download_dataset(self, version=1):
        """Download dataset from Roboflow in COCO format"""
        print(f"Downloading dataset: {self.project_name} from workspace: {self.workspace}")
        try:
            project = self.rf.workspace(self.workspace).project(self.project_name)
            dataset = project.version(version).download("coco", location=self.dataset_path)
            print(f"Dataset downloaded to: {self.dataset_path}")
            
            # Load and display dataset info from COCO annotations
            self._display_coco_info()
            
            return True
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            print("Please check your API key and project name")
            return False
    
    def _display_coco_info(self):
        """Display information from COCO annotation files"""
        annotation_files = []
        for root, dirs, files in os.walk(self.dataset_path):
            for file in files:
                if file.endswith('.json') and 'annotations' in file.lower():
                    annotation_files.append(os.path.join(root, file))
        
        if annotation_files:
            with open(annotation_files[0], 'r') as f:
                coco_data = json.load(f)
            
            categories = coco_data.get('categories', [])
            print(f"Dataset info: {len(categories)} classes")
            class_names = [cat['name'] for cat in sorted(categories, key=lambda x: x['id'])]
            print(f"Classes: {class_names}")
    
    def examine_dataset(self):
        """Examine the downloaded COCO dataset structure and classes"""
        print("\n=== Dataset Examination ===")
        
        # Check directory structure
        if not os.path.exists(self.dataset_path):
            print(f"Dataset path {self.dataset_path} not found!")
            return False
        
        # Find COCO annotation files
        annotation_files = []
        for root, dirs, files in os.walk(self.dataset_path):
            for file in files:
                if file.endswith('.json'):
                    annotation_files.append(os.path.join(root, file))
        
        print(f"Found {len(annotation_files)} annotation files")
        
        # Examine COCO annotation structure
        if annotation_files:
            with open(annotation_files[0], 'r') as f:
                coco_data = json.load(f)
            
            print(f"Images: {len(coco_data.get('images', []))}")
            print(f"Annotations: {len(coco_data.get('annotations', []))}")
            print(f"Categories: {len(coco_data.get('categories', []))}")
            
            print("\nClass distribution:")
            categories = coco_data.get('categories', [])
            for cat in categories:
                print(f"  ID {cat['id']}: {cat['name']}")
        
        # Count images in different splits
        for root, dirs, files in os.walk(self.dataset_path):
            if any(f.lower().endswith(('.jpg', '.jpeg', '.png')) for f in files):
                image_files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                split_name = os.path.basename(root)
                if split_name != self.dataset_path:
                    print(f"  {split_name.capitalize()}: {len(image_files)} images")
        
        return True
    
    def check_image_orientations(self):
        """Check and fix image orientations"""
        print("\n=== Checking Image Orientations ===")
        
        images_dir = os.path.join(self.dataset_path, "train")
        if not os.path.exists(images_dir):
            # Try alternative structure
            for root, dirs, files in os.walk(self.dataset_path):
                if any(f.endswith(('.jpg', '.jpeg', '.png')) for f in files):
                    images_dir = root
                    break
        
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            image_files.extend(Path(images_dir).glob(ext))
        
        print(f"Found {len(image_files)} images")
        
        # Sample a few images to check orientation
        sample_size = min(10, len(image_files))
        for i, img_path in enumerate(image_files[:sample_size]):
            img = cv2.imread(str(img_path))
            h, w = img.shape[:2]
            print(f"  {img_path.name}: {w}x{h}")
        
        return True
    
    def resize_images(self):
        """Resize images to target dimensions from all splits (train/valid/test)"""
        print(f"\n=== Resizing Images to {self.target_size} ===")
        
        os.makedirs(self.processed_path, exist_ok=True)
        os.makedirs(os.path.join(self.processed_path, "images"), exist_ok=True)
        os.makedirs(os.path.join(self.processed_path, "annotations"), exist_ok=True)
        
        # Find all image directories (train, valid, test)
        image_dirs = []
        for root, dirs, files in os.walk(self.dataset_path):
            if any(f.endswith(('.jpg', '.jpeg', '.png')) for f in files):
                image_dirs.append(root)
        
        if not image_dirs:
            print("No images found!")
            return False
        
        print(f"Found image directories: {[os.path.basename(d) for d in image_dirs]}")
        
        resized_count = 0
        for images_dir in image_dirs:
            split_name = os.path.basename(images_dir)
            print(f"Processing {split_name} split...")
            
            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png']:
                image_files.extend(Path(images_dir).glob(ext))
            
            print(f"  Found {len(image_files)} images in {split_name}")
            
            for img_path in image_files:
                try:
                    # Load image
                    img = cv2.imread(str(img_path))
                    
                    # Resize while maintaining aspect ratio
                    h, w = img.shape[:2]
                    scale = min(self.target_size[0]/w, self.target_size[1]/h)
                    new_w = int(w * scale)
                    new_h = int(h * scale)
                    
                    resized_img = cv2.resize(img, (new_w, new_h))
                    
                    # Create padded image
                    padded_img = np.zeros((self.target_size[1], self.target_size[0], 3), dtype=np.uint8)
                    y_offset = (self.target_size[1] - new_h) // 2
                    x_offset = (self.target_size[0] - new_w) // 2
                    padded_img[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized_img
                    
                    # Save resized image
                    output_path = os.path.join(self.processed_path, "images", img_path.name)
                    cv2.imwrite(output_path, padded_img)
                    resized_count += 1
                    
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
        
        print(f"Resized {resized_count} total images from all splits")
        return True
    
    def setup_augmentation_pipeline(self):
        """Setup Albumentations pipeline for data augmentation"""
        return A.Compose([
            A.OneOf([
                A.RandomCrop(height=int(self.target_size[1]*0.8), width=int(self.target_size[0]*0.8), p=0.3),
                A.CenterCrop(height=int(self.target_size[1]*0.9), width=int(self.target_size[0]*0.9), p=0.3),
            ], p=0.4),
            A.Rotate(limit=6, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.ToGray(p=0.3),
            A.Resize(self.target_size[1], self.target_size[0]),
        ], bbox_params=A.BboxParams(format='coco', label_fields=['class_labels']))
    
    def apply_augmentations(self, multiplier=3):
        """Apply data augmentations to increase dataset size - combines all splits"""
        print(f"\n=== Applying Data Augmentations (x{multiplier}) ===")
        
        transform = self.setup_augmentation_pipeline()
        
        # Find and combine all annotation files from all splits
        annotation_files = []
        for root, dirs, files in os.walk(self.dataset_path):
            for file in files:
                if file.endswith('.json') and 'coco' in file.lower():
                    annotation_files.append(os.path.join(root, file))
        
        if not annotation_files:
            print("No annotation files found!")
            print(f"Searched in: {self.dataset_path}")
            return False
        
        print(f"Found annotation files: {[os.path.basename(f) for f in annotation_files]}")
        
        # Combine all COCO data from different splits
        combined_images = []
        combined_annotations = []
        combined_categories = []
        
        current_img_id = 1
        current_ann_id = 1
        img_id_mapping = {}  # Map old image IDs to new ones
        
        for ann_file in annotation_files:
            split_name = os.path.basename(os.path.dirname(ann_file))
            print(f"Processing {split_name} annotations...")
            
            with open(ann_file, 'r') as f:
                coco_data = json.load(f)
            
            # Store categories (should be same across splits)
            if not combined_categories:
                combined_categories = coco_data['categories']
            
            # Process images with new IDs
            for img in coco_data['images']:
                old_img_id = img['id']
                img_copy = img.copy()
                img_copy['id'] = current_img_id
                img_id_mapping[old_img_id] = current_img_id
                combined_images.append(img_copy)
                current_img_id += 1
            
            # Process annotations with updated image IDs
            for ann in coco_data['annotations']:
                ann_copy = ann.copy()
                ann_copy['id'] = current_ann_id
                ann_copy['image_id'] = img_id_mapping[ann['image_id']]
                combined_annotations.append(ann_copy)
                current_ann_id += 1
        
        # Create combined COCO data
        combined_coco = {
            'images': combined_images,
            'annotations': combined_annotations,
            'categories': combined_categories
        }
        
        print(f"Combined dataset: {len(combined_images)} images, {len(combined_annotations)} annotations")
        
        augmented_images = []
        augmented_annotations = []
        new_img_id = max([img['id'] for img in combined_images]) + 1
        new_ann_id = max([ann['id'] for ann in combined_annotations]) + 1
        
        print(f"Processing {len(combined_images)} images for augmentation...")
        processed_count = 0
        
        for img_info in combined_images:
            img_path = os.path.join(self.processed_path, "images", img_info['file_name'])
            
            if not os.path.exists(img_path):
                print(f"Image not found: {img_path}")
                continue
            
            processed_count += 1
            
            # Load image
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Get annotations for this image
            img_annotations = [ann for ann in combined_annotations if ann['image_id'] == img_info['id']]
            
            # Create augmented versions
            for aug_idx in range(multiplier):
                try:
                    # Prepare bboxes for augmentation - normalize them first
                    bboxes = []
                    class_labels = []
                    
                    for ann in img_annotations:
                        bbox = ann['bbox']  # [x, y, width, height] in COCO format
                        
                        # Normalize bbox coordinates to [0,1] range for Albumentations
                        x, y, width, height = bbox
                        x_norm = x / img_info['width']
                        y_norm = y / img_info['height']
                        width_norm = width / img_info['width']
                        height_norm = height / img_info['height']
                        
                        # Clamp values to [0,1] range to handle any edge cases
                        x_norm = max(0, min(1, x_norm))
                        y_norm = max(0, min(1, y_norm))
                        width_norm = max(0, min(1, width_norm))
                        height_norm = max(0, min(1, height_norm))
                        
                        # Make sure bbox doesn't go outside image bounds
                        if x_norm + width_norm > 1.0:
                            width_norm = 1.0 - x_norm
                        if y_norm + height_norm > 1.0:
                            height_norm = 1.0 - y_norm
                        
                        # Skip if bbox is too small or invalid
                        if width_norm <= 0 or height_norm <= 0:
                            continue
                            
                        bboxes.append([x_norm, y_norm, width_norm, height_norm])
                        class_labels.append(ann['category_id'])
                    
                    # Skip if no valid bboxes
                    if not bboxes:
                        continue
                    
                    # Apply augmentation
                    augmented = transform(image=image, bboxes=bboxes, class_labels=class_labels)
                    aug_image = augmented['image']
                    aug_bboxes = augmented['bboxes']
                    aug_labels = augmented['class_labels']
                    
                    # Save augmented image
                    aug_filename = f"{img_info['file_name'].split('.')[0]}_aug_{aug_idx}.jpg"
                    aug_path = os.path.join(self.processed_path, "images", aug_filename)
                    aug_image_bgr = cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(aug_path, aug_image_bgr)
                    
                    # Create new image info
                    new_img_info = {
                        'id': new_img_id,
                        'file_name': aug_filename,
                        'width': self.target_size[0],
                        'height': self.target_size[1]
                    }
                    augmented_images.append(new_img_info)
                    
                    # Create new annotations - convert normalized bboxes back to absolute coordinates
                    for bbox, label in zip(aug_bboxes, aug_labels):
                        # Convert normalized bbox back to absolute coordinates
                        x_norm, y_norm, width_norm, height_norm = bbox
                        x_abs = x_norm * self.target_size[0]
                        y_abs = y_norm * self.target_size[1]
                        width_abs = width_norm * self.target_size[0]
                        height_abs = height_norm * self.target_size[1]
                        
                        new_ann = {
                            'id': new_ann_id,
                            'image_id': new_img_id,
                            'category_id': label,
                            'bbox': [x_abs, y_abs, width_abs, height_abs],
                            'area': width_abs * height_abs,
                            'iscrowd': 0
                        }
                        augmented_annotations.append(new_ann)
                        new_ann_id += 1
                    
                    new_img_id += 1
                    
                except Exception as e:
                    print(f"Error augmenting image {img_info['file_name']}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
        
        # Update combined COCO data with augmented samples
        combined_coco['images'].extend(augmented_images)
        combined_coco['annotations'].extend(augmented_annotations)
        
        # Save updated annotations
        output_ann_path = os.path.join(self.processed_path, "annotations", "instances_train.json")
        with open(output_ann_path, 'w') as f:
            json.dump(combined_coco, f, indent=2)
        
        print(f"Processed {processed_count} original images")
        print(f"Generated {len(augmented_images)} augmented images")
        print(f"Total dataset size: {len(combined_coco['images'])} images")
        
        return True

def main():
    print("Chess Dataset Processor for Detectron2")
    print("=====================================")
    
    # Get API key and project details
    api_key = "lyZGDDBSD56FML07xYfy"
    project_name = "chess-full-agdjt"
    workspace = "erdem-2bfe6"
    version = 1
    
    # Initialize processor
    processor = ChessDataProcessor(api_key, project_name, workspace)
    
    # Step 1: Download dataset using API (only if not already downloaded)
    if os.path.exists(processor.dataset_path) and len(os.listdir(processor.dataset_path)) > 0:
        print(f"\n✅ Dataset already exists at {processor.dataset_path}")
        processor._display_coco_info()
    else:
        print(f"\n🔄 Step 1: Downloading dataset...")
        if not processor.download_dataset(version=version):
            print("❌ Failed to download dataset!")
            return
        print("✅ Dataset downloaded successfully!")
    
    # Check if processing is already done
    if os.path.exists(processor.processed_path) and os.path.exists(os.path.join(processor.processed_path, "annotations", "instances_train.json")):
        print(f"\n✅ Processed dataset already exists at {processor.processed_path}")
        
        # Quick check of processed data
        ann_path = os.path.join(processor.processed_path, "annotations", "instances_train.json")
        with open(ann_path, 'r') as f:
            coco_data = json.load(f)
        print(f"📊 Found {len(coco_data['images'])} processed images")
        print("✅ Skipping processing steps!")
        
    else:
        # Step 2: Examine dataset
        print(f"\n🔄 Step 2: Examining dataset...")
        processor.examine_dataset()
        print("✅ Dataset examination complete!")
        
        # Step 3: Check orientations
        print(f"\n🔄 Step 3: Checking image orientations...")
        processor.check_image_orientations()
        print("✅ Image orientation check complete!")
        
        # Step 4: Resize images
        print(f"\n🔄 Step 4: Resizing images to {processor.target_size}...")
        processor.resize_images()
        print("✅ Image resizing complete!")
        
        # Step 5: Apply augmentations
        print(f"\n🔄 Step 5: Applying data augmentations...")
        processor.apply_augmentations(multiplier=3)
        print("✅ Data augmentation complete!")
    
    print(f"\n🎉 Dataset processing complete!")
    print(f"📂 Processed dataset location: {processor.processed_path}")
    print("🚀 Ready for Detectron2 training!")

if __name__ == "__main__":
    main()