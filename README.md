# Phragmites-CNN

Convolutional neural network models for detecting and segmenting *Phragmites australis* in drone imagery, developed in the Wood Ecology Lab at Brigham Young University.

## Background

*Phragmites australis* ssp. *australis* is rapidly invading North American wetlands, displacing native species and disrupting ecosystems. Drone imagery combined with automated detection could help researchers and land managers monitor its spread. This project explores that approach using imagery from Farmington Bay, Utah.

## Models

### U-Net (segmentation)
Produces a pixel-level mask of Phragmites in a drone image.
- Input: 1024x1024 masked images
- Training: batch size 16, 10 epochs, Adam optimizer
- Results: 83-88% accuracy, average loss of 0.01

### VGG CNN (classification / heatmaps)
Classifies image tiles as Phragmites or not Phragmites and produces a heatmap showing where Phragmites was detected across a sample image. Training data was created by splitting images into tiles with patching.py and manually sorting them into three folders based on how much Phragmites each showed. Quantitative metrics were not recorded for this model, so results are shown qualitatively below.

## Example Results
![VGG heatmap example](sampleVGGResults/heatmap_11_1024x1024.png)
![Unet model demonstration](U-Net%20Training.pdf)

## Workflow

This repo is provided as a record of the project rather than a ready-to-run package. Not all training data is included, and dependencies may need adjusting. The steps below describe how the models were used.

### VGG (tile classification and heatmaps)
1. Split drone images into tiles with `patching.py`.
2. Manually sort a set of tiles into three folders: Phragmites, no Phragmites, and small amount of Phragmites.
3. Train the VGG model on the sorted tiles with `vgg.py`.
4. Run the trained model over the tiles of a new image with `[script name]` to generate a heatmap. Sample outputs are in `sampleVGGResults/`.

### U-Net (segmentation)
1. Prepare 1024x1024 images with matching binary masks.
2. Train with `unet.py` (batch size 16, 10 epochs, Adam optimizer).
3. Run the trained model on new images with `Ai_model.py` to produce masks.

## Data note

Only sample images are included. The full dataset belongs to the Wood Ecology Lab, and samples are shared here for demonstration only.

## Contact

James Gibson | kommod57@gmail.com
