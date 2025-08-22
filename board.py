import os
import random
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from roboflow import Roboflow

from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.engine import DefaultTrainer, DefaultPredictor
from detectron2.data.datasets import register_coco_instances
from detectron2.data import MetadataCatalog, DatasetCatalog, build_detection_test_loader
from detectron2.utils.visualizer import Visualizer
from detectron2.evaluation import COCOEvaluator, inference_on_dataset


class BoardRecognizer:
    def __init__(self, project_name, version_number, workspace_name="erdem-2bfe6", output_root="./output"):
        self.project_name = project_name
        self.version_number = version_number
        self.workspace_name = workspace_name
        self.output_dir = os.path.join(output_root, project_name)
        self.cfg = None
        self.trainer = None
        self.predictor = None

    def download_and_register_dataset(self):
        rf = Roboflow(api_key="lyZGDDBSD56FML07xYfy")
        project = rf.workspace(self.workspace_name).project(self.project_name)

        dataset_dir = os.path.join("./data", self.project_name)
        if not os.path.exists(dataset_dir):
            dataset = project.version(self.version_number).download("coco", location=dataset_dir)
            dataset_path = Path(dataset.location)
        else:
            dataset_path = Path(dataset_dir)

        for split in ["train", "valid", "test"]:
            register_coco_instances(
                f"chess_{split}",
                {},
                str(dataset_path / split / "_annotations.coco.json"),
                str(dataset_path / split)
            )

        return dataset_path

    def get_config(self, num_classes=2):
        cfg = get_cfg()
        cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
        cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml")
        cfg.DATASETS.TRAIN = ("chess_train",)
        cfg.DATASETS.TEST = ("chess_valid",)
        cfg.DATALOADER.NUM_WORKERS = 2
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
        cfg.SOLVER.IMS_PER_BATCH = 2
        cfg.SOLVER.BASE_LR = 0.00025
        cfg.SOLVER.MAX_ITER = 3000
        cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 128
        cfg.TEST.EVAL_PERIOD = 500
        cfg.OUTPUT_DIR = self.output_dir
        os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
        self.cfg = cfg

    def train(self):
        self.trainer = DefaultTrainer(self.cfg)
        self.trainer.resume_or_load(resume=False)
        output_model_path = os.path.join(self.cfg.OUTPUT_DIR, "model_final.pth")
        if not os.path.exists(output_model_path):
            self.trainer.train()
        else:
            print("Model already trained — skipping training.")

    def evaluate(self):
        self.cfg.DATASETS.TEST = ("chess_test",)
        evaluator = COCOEvaluator("chess_test", self.cfg, False, output_dir=self.cfg.OUTPUT_DIR)
        test_loader = build_detection_test_loader(self.cfg, "chess_test")
        results = inference_on_dataset(self.trainer.model, test_loader, evaluator)
        print("Evaluation results:", results)

    def infer_on_images(self, image_dir, dataset_name="chess_train"):
        self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
        self.cfg.MODEL.WEIGHTS = os.path.join(self.cfg.OUTPUT_DIR, "model_final.pth")
        self.predictor = DefaultPredictor(self.cfg)

        input_dir = Path(image_dir)
        output_dir = input_dir / "Output"
        os.makedirs(output_dir, exist_ok=True)

        for filename in os.listdir(input_dir):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                image_path = input_dir / filename
                image = cv2.imread(str(image_path))
                outputs = self.predictor(image)

                v = Visualizer(image[:, :, ::-1], metadata=MetadataCatalog.get(dataset_name), scale=1.0)
                out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
                result_img = out.get_image()[:, :, ::-1]
                cv2.imwrite(str(output_dir / filename), result_img)
                print(f"Inference done: {filename} → saved to {output_dir / filename}")

    def visualize_samples(self, dataset_name, desired_categories=None, num_samples=3):
        dataset_dicts = DatasetCatalog.get(dataset_name)
        metadata = MetadataCatalog.get(dataset_name)
        thing_classes = metadata.thing_classes

        filtered_dicts = []

        for d in dataset_dicts:
            for ann in d["annotations"]:
                category_id = ann["category_id"]
                if 0 <= category_id < len(thing_classes):
                    class_name = thing_classes[category_id]
                    if desired_categories is None or class_name in desired_categories:
                        filtered_dicts.append(d)
                        break  # only once per image

        print(f"Found {len(filtered_dicts)} matching images for categories: {desired_categories}")

        for d in random.sample(filtered_dicts, min(num_samples, len(filtered_dicts))):
            img = cv2.imread(d["file_name"])
            visualizer = Visualizer(img[:, :, ::-1], metadata=metadata, scale=0.5)
            vis = visualizer.draw_dataset_dict(d)
            img_rgb = vis.get_image()[:, :, ::-1]
            plt.figure(figsize=(10, 10))
            plt.imshow(img_rgb)
            plt.axis('off')
            plt.title(f"Filtered: {desired_categories}")
            plt.show()
