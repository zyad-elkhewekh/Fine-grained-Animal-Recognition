# Fine-grained Animal Recognition

Computer Vision project, Fall 2026. The system decides whether an image shows a bird, cat or dog, then recognizes its species or breed.

## Pipeline

```mermaid
flowchart TD
    A[Input image] --> B{Bird, cat or dog?}
    B -->|Bird| C[YOLO detection, cropped bird]
    B -->|Bird| D[U-Net segmentation, black background]
    C --> E[Few-shot recognition]
    D --> F[Few-shot recognition]
    B -->|Cat or dog| G[U-Net segmentation, black background]
    G --> H[Breed classification]
```

## Models

| Task | Model | Details |
|---|---|---|
| Parent classification | ResNet18 (pretrained) | 224×224, weighted cross-entropy, 80/20 split |
| Segmentation | U-Net, ResNet34 encoder | 4 classes (background, bird, cat, dog), 256×256, cross-entropy + Dice |
| Bird detection | YOLO (Ultralytics) | 640×640, one class |
| Bird recognition | ResNet50 embedding network | 256-d embeddings, batch-hard triplet loss, 10% of subclasses held out |
| Cat and dog recognition | ResNet18 (pretrained) | Trained on original and on segmented images |

## Dataset

The dataset is not included in this repository. Place it like this:

```
Dataset/
├── Birds/  (images/, masks/, bboxes/)
├── Cats/   (images/, masks/)
└── Dogs/   (images/, masks/)
```

Each of these folders has one subfolder per subclass.

## Installation

Python 3.10 or newer.

```bash
python -m venv venv
venv\Scripts\activate        # Linux/macOS: source venv/bin/activate
pip install torch torchvision ultralytics segmentation-models-pytorch opencv-python pillow numpy pandas scikit-learn matplotlib tqdm
```

## Trained weights

The test scripts expect these files:

```
outputs/
├── splits.csv
├── parent class Classification/best_parent_model.pt
├── part_b_segmentation/best_seg_unet.pt
├── part_c_detection/bird_detector/weights/best.pt
├── fsl-detected/best_encoder.pt
├── fsl-segmented/best_encoder.pt
└── Cat & Dog Recognition/best_segmented.pt
```

## Training

Run the stages in this order, since later ones depend on earlier outputs.

1. **Parent classification** (`parent class Classification/`): creates the shared train/validation split and trains the classifier.
2. **Segmentation** (`animal_segmentation/animal_multi_class_segmentation.py`): update the dataset and split paths, which point to Kaggle.
3. **Detection** (`bird-detection-model.ipynb`).
4. **Bird few-shot, detected** (`bird-fsl-detected/`).
5. **Bird few-shot, segmented:**
   ```bash
   python bird-fsl-segmented/run_fsl_segmented.py
   ```
6. **Cat and dog recognition** (run inside its folder):
   ```bash
   python train.py --mode original
   python train.py --mode segmented
   python evaluate.py --mask-dir <predicted_masks>
   ```
   Without `--mask-dir`, evaluation uses the ground-truth masks.

## Testing

### Integrated test

```bash
python integrated_test.py --images test_images --data Dataset
```

For each image, `test_results/` gets a text file with the parent class and subclass, and a segmentation mask. Birds also get a detection image, and their subclass line shows both the detected and segmented results.

### Individual test (unseen birds)

```bash
python individual_test.py --anchor anchor.jpg --images unseen_birds
```

Finds the image most similar to the anchor, or reports `no match`. Use `--use detected` to switch models. The result is saved to `individual_result.txt`.

## Results
 
All scores are on validation data.
 
| Task | Result |
|---|---|
| Parent classification | Accuracy 98.73% |
| Segmentation | mIoU 0.917 (background 0.971, bird 0.894, cat 0.899, dog 0.902) |
| Bird detection | mAP50 0.906, mAP50-95 0.496, precision 0.769, recall 0.930 |
| Cat and dog, original images | Accuracy 91.32% |
| Cat and dog, segmented images | Accuracy 90.81% (ground-truth masks) |
 
### Bird few-shot recognition
 
| Input | Top-1 | Top-5 | Unseen 1-shot | No-match threshold |
|---|---|---|---|---|
| Detected crop | 81.78% | 96.80% | 84.81% | 1.14 |
| Segmented bird | 73.67% | 93.48% | 80.19% | 1.09 |
 
### Training and testing times
 
| Model | Training | Validation / testing |
|---|---|---|
| Parent classification | 105.3 min | 58.9 s |
| Segmentation | 245.5 min | 28.3 min (total over 25 epochs) |
| Bird detection | _add_ | 689.1 s |
| Bird few-shot, detected | 34.8 min | 32.2 s |
| Bird few-shot, segmented | 34.4 min | 28.3 s |
| Cat and dog, original | 68.3 min | 37.5 ms per image |
| Cat and dog, segmented | 74.4 min | 58.9 ms per image |
 
## Team
 
| Member | Part |
|---|---|
| Mariam | Dataset preparation and parent classification |
| Ahmed | Multi-class segmentation |
| Azad | Bird object detection |
| Zeyad | Bird few-shot recognition (detected images) |
| Yousef | Bird few-shot recognition (segmented images) |
| Sadek | Cat and dog recognition |
