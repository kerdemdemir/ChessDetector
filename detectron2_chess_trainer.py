import os
import json
import cv2
import numpy as np
from detectron2 import model_zoo
from detectron2.engine import DefaultTrainer, DefaultPredictor
from detectron2.config import get_cfg
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog, DatasetCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.evaluation import COCOEvaluator
import torch

class ChessDetectron2Trainer:
    def __init__(self, dataset_path="chess_processed"):
        self.dataset_path = dataset_path
        self.cfg = get_cfg()
        self.setup_config()
        
    def register_datasets(self):
        """Register chess datasets with Detectron2"""
        
        # Look for COCO annotation files in the dataset
        ann_path = os.path.join(self.dataset_path, "annotations", "instances_train.json")
        img_path = os.path.join(self.dataset_path, "images")
        
        # Alternative paths if the above don't exist
        if not os.path.exists(ann_path):
            # Try different annotation file patterns
            for root, dirs, files in os.walk(self.dataset_path):
                for file in files:
                    if file.endswith('.json') and ('train' in file or 'annotation' in file):
                        ann_path = os.path.join(root, file)
                        break
                if os.path.exists(ann_path):
                    break
        
        # Find images directory
        if not os.path.exists(img_path):
            for root, dirs, files in os.walk(self.dataset_path):
                if any(f.lower().endswith(('.jpg', '.jpeg', '.png')) for f in files):
                    img_path = root
                    break
        
        if not os.path.exists(ann_path):
            raise FileNotFoundError(f"COCO annotation file not found in: {self.dataset_path}")
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Images directory not found in: {self.dataset_path}")
        
        # Load annotation file to get class names
        with open(ann_path, 'r') as f:
            coco_data = json.load(f)
        
        # Extract class names from categories
        chess_classes = []
        for category in sorted(coco_data['categories'], key=lambda x: x['id']):
            chess_classes.append(category['name'])
        
        print(f"Found {len(chess_classes)} classes: {chess_classes}")
        
        # Register training dataset
        register_coco_instances("chess_train", {}, ann_path, img_path)
        
        # Set metadata
        MetadataCatalog.get("chess_train").thing_classes = chess_classes
        
        print("✅ Datasets registered successfully!")
        print(f"🖼️ Training images: {img_path}")
        print(f"📄 Training annotations: {ann_path}")
        
        return len(chess_classes)
        
    def setup_config(self, num_classes=12):
        """Setup Detectron2 configuration"""
        
        # Use COCO-Detection model with ResNet-50 backbone
        self.cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
        
        # Set datasets
        self.cfg.DATASETS.TRAIN = ("chess_train",)
        self.cfg.DATASETS.TEST = ()
        
        # Download pre-trained weights
        self.cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml")
        
        # Set number of classes (will be updated after dataset registration)
        self.cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
        
        # Training parameters
        self.cfg.SOLVER.IMS_PER_BATCH = 2  # Adjust based on GPU memory
        self.cfg.SOLVER.BASE_LR = 0.00025
        self.cfg.SOLVER.MAX_ITER = 3000  # Adjust based on dataset size
        self.cfg.SOLVER.STEPS = []
        self.cfg.SOLVER.GAMMA = 0.1
        
        # Model parameters
        self.cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 512
        self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
        
        # Input format
        self.cfg.INPUT.FORMAT = "BGR"
        self.cfg.INPUT.MIN_SIZE_TRAIN = (640,)
        self.cfg.INPUT.MAX_SIZE_TRAIN = 640
        self.cfg.INPUT.MIN_SIZE_TEST = 640
        self.cfg.INPUT.MAX_SIZE_TEST = 640
        
        # Output directory
        self.cfg.OUTPUT_DIR = "./output_chess"
        os.makedirs(self.cfg.OUTPUT_DIR, exist_ok=True)
        
    def train(self):
        """Train the model"""
        print("Starting training...")
        
        trainer = DefaultTrainer(self.cfg)
        trainer.resume_or_load(resume=False)
        trainer.train()
        
        print("Training completed!")
        
    def evaluate_model(self, model_path=None):
        """Evaluate the trained model"""
        if model_path:
            self.cfg.MODEL.WEIGHTS = model_path
        else:
            self.cfg.MODEL.WEIGHTS = os.path.join(self.cfg.OUTPUT_DIR, "model_final.pth")
        
        predictor = DefaultPredictor(self.cfg)
        
        # Load a test image for visualization
        test_images_path = os.path.join(self.dataset_path, "images")
        test_images = [f for f in os.listdir(test_images_path) if f.endswith(('.jpg', '.png'))]
        
        if test_images:
            test_img_path = os.path.join(test_images_path, test_images[0])
            im = cv2.imread(test_img_path)
            
            outputs = predictor(im)
            
            # Visualize results
            v = Visualizer(im[:, :, ::-1], MetadataCatalog.get("chess_train"), scale=1.2)
            out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
            
            # Save visualization
            result_path = os.path.join(self.cfg.OUTPUT_DIR, "sample_prediction.jpg")
            cv2.imwrite(result_path, out.get_image()[:, :, ::-1])
            print(f"Sample prediction saved to: {result_path}")
            
            # Print detection summary
            instances = outputs["instances"]
            print(f"Detected {len(instances)} objects:")
            for i in range(len(instances)):
                class_id = instances.pred_classes[i].item()
                score = instances.scores[i].item()
                class_name = MetadataCatalog.get("chess_train").thing_classes[class_id]
                print(f"  {class_name}: {score:.3f}")
    
    def create_inference_script(self):
        """Create a script for inference on new images"""
        inference_code = '''
import cv2
import os
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog

def setup_predictor(model_path="./output_chess/model_final.pth"):
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
    cfg.MODEL.WEIGHTS = model_path
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 12
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
    cfg.INPUT.FORMAT = "BGR"
    
    # Set chess piece classes
    chess_classes = [
        'white_pawn', 'white_rook', 'white_knight', 'white_bishop', 'white_queen', 'white_king',
        'black_pawn', 'black_rook', 'black_knight', 'black_bishop', 'black_queen', 'black_king'
    ]
    MetadataCatalog.get("chess_inference").thing_classes = chess_classes
    
    return DefaultPredictor(cfg)

def detect_chess_pieces(image_path, predictor, output_path=None):
    im = cv2.imread(image_path)
    outputs = predictor(im)
    
    # Visualize
    v = Visualizer(im[:, :, ::-1], MetadataCatalog.get("chess_inference"), scale=1.2)
    out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
    
    if output_path:
        cv2.imwrite(output_path, out.get_image()[:, :, ::-1])
        print(f"Result saved to: {output_path}")
    else:
        cv2.imshow("Chess Detection", out.get_image()[:, :, ::-1])
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    # Return detection results
    instances = outputs["instances"]
    results = []
    for i in range(len(instances)):
        class_id = instances.pred_classes[i].item()
        score = instances.scores[i].item()
        bbox = instances.pred_boxes[i].tensor.cpu().numpy()[0]
        class_name = MetadataCatalog.get("chess_inference").thing_classes[class_id]
        
        results.append({
            'class': class_name,
            'confidence': score,
            'bbox': bbox.tolist()
        })
    
    return results

if __name__ == "__main__":
    predictor = setup_predictor()
    
    # Example usage
    image_path = "path_to_your_chess_image.jpg"
    if os.path.exists(image_path):
        results = detect_chess_pieces(image_path, predictor, "detection_result.jpg")
        print("Detected pieces:")
        for result in results:
            print(f"  {result['class']}: {result['confidence']:.3f}")
    else:
        print("Please provide a valid image path")
'''
        
        with open("chess_inference.py", "w") as f:
            f.write(inference_code)
        
        print("Inference script created: chess_inference.py")

def main():
    print("Chess Piece Detection with Detectron2")
    print("====================================")
    
    # Check if processed dataset exists
    if not os.path.exists("chess_processed"):
        print("❌ Processed dataset not found!")
        print("Please run chess_data_processor.py first to download and process the dataset")
        return
    
    # Initialize trainer
    trainer = ChessDetectron2Trainer("chess_processed")
    
    # Register datasets and get number of classes
    print("\n📊 Registering datasets...")
    num_classes = trainer.register_datasets()
    
    # Update config with correct number of classes
    trainer.cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
    print(f"🎯 Model configured for {num_classes} classes")
    
    # Train model
    print("\n🚀 Starting training...")
    trainer.train()
    
    # Evaluate model
    print("\n📈 Evaluating model...")
    trainer.evaluate_model()
    
    # Create inference script
    trainer.create_inference_script()
    
    print("\n🎉 Training completed!")
    print("📂 Model saved in: ./output_chess/")
    print("🔧 Use chess_inference.py for detecting pieces in new images")

if __name__ == "__main__":
    main()