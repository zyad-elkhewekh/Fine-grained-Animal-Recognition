# Bird few-shot recognition: results and guide

## In one sentence

The model learns to turn a bird picture into a short numeric description. It identifies a species by comparing that description with a few labeled example pictures, so a new species can be added by supplying examples instead of retraining the network.

## What the terms mean

- **Embedding:** a vector of 128 numbers made from an image. Pictures of visually similar birds should have similar vectors.
- **Few-shot:** the recognizer receives only a few labeled examples of each species. This run uses five examples per species.
- **Support set:** those labeled example pictures. They are averaged into one representative vector, called a **prototype**, for each species.
- **Query:** a new picture to classify. The model compares its vector with all prototypes and selects the closest one.
- **Episodic training:** training repeatedly simulates a small recognition task: show examples for several species, then teach the model to match other pictures of those species. The loss printed each epoch measures how often those matches are wrong; lower is better.
- **Detector crop:** YOLO first locates the bird with a rectangle. The recognizer then sees the cropped bird instead of the whole scene.

## Validation setup and results

The dataset contains 11,431 bird images in 195 species. A fixed seed assigned 156 whole species to representation training and held 39 different species out. The model never trained on those 39 species. For each held-out species, five images from the shared training split formed its support set; the official validation images for that species were the queries. This is a 39-way recognition task, so random guessing would score about 2.6%.

| Recognition input | Correct queries | Top-1 accuracy | Macro accuracy |
| --- | ---: | ---: | ---: |
| Full image | 269 / 457 | 58.9% | 59.0% |
| YOLO crop | 288 / 457 | 63.0% | 62.9% |

YOLO cropping improved top-1 accuracy by 4.2 percentage points (19 more correct query images). Macro accuracy gives every species equal weight, which helps reveal whether performance comes from only the larger classes. The comparison uses ground-truth boxes to crop the five support examples and YOLO-predicted boxes for query images. Both branches use the same recognition network and the same query images.

The crop branch took 21.8 seconds for the 457 queries on the RTX 4050, including detection and embedding (about 48 ms per query). Full-image query embedding took 3.3 seconds. The eight training epochs took 368 seconds. These are measurements from this local run and can vary with hardware and software versions.

## Files

- `Bird Few-Shot Recognition/bird_fewshot.py`: the complete training, evaluation, detector comparison, and inference implementation.
- `outputs/Bird Few-Shot Recognition/bird_fewshot.pt`: trained 45 MB embedding model checkpoint.
- `outputs/Bird Few-Shot Recognition/fewshot_validation_results.json`: detailed per-species results and timings.
- `outputs/Bird Few-Shot Recognition/fewshot_training_history.json`: episodic loss for each epoch and training time.
- `outputs/Bird Few-Shot Recognition/species_split.json`: exact train-species and held-out-species lists.
- `outputs/Bird Few-Shot Recognition/fewshot_detection_comparison.png`: visual comparison of both accuracies.

## Run it again

From `Fine-grained-Animal-Recognition` with PyTorch, torchvision, Pillow, NumPy, matplotlib, and Ultralytics installed:

```powershell
python "Bird Few-Shot Recognition\bird_fewshot.py" --data-root ..\CVDatasetFall26
```

Training defaults to eight epochs, 60 five-way episodes per epoch, with five support and five query examples inside each training episode. It starts from ImageNet-trained ResNet-18 weights, which give the model useful general visual features before it learns bird-specific similarity. The script saves the checkpoint after every epoch. To recompute validation metrics without training again:

```powershell
python "Bird Few-Shot Recognition\bird_fewshot.py" --data-root ..\CVDatasetFall26 --evaluate-only
```

For use by the integrated pipeline, load `EmbeddingNet`, restore `state["model"]` from the checkpoint, prepare labeled support rows with `path`, `species`, and (for detector mode) `bbox`, then call `recognize_image(model, query_path, support_rows, device, detector=...)`. With no detector it recognizes full images; when a YOLO detector is provided, support examples are cropped from their boxes and the query is cropped from the detector's predicted box.

## Important limits

This experiment tests unseen-species recognition with five examples per species. It does not measure the detector's box accuracy; the detector already has its own metrics in `outputs/part_c_detection/detection_results.json`. The recognizer always chooses one of the known support species. It does not yet reject an image as "unknown"; add a distance threshold, calibrated on validation data, if the final pipeline needs a no-match response. Performance is promising over chance but there is still substantial room to improve, and the held-out split contains 39 species rather than all 195.
