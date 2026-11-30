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
Classifies image tiles as Phragmites or not Phragmites and produces a heatmap showing where Phragmites was detected across a sample image. Training is done by inputing images into patching.py and manually putting those images into folders that by the users judgment that tile shows phragmites, it doesnt show phragmites, or it shows a small amount of phragmites. Quantitative metrics were not recorded for this model, so results are shown qualitatively below.

## Example Results:
![VGG heatmap example](sampleVGGResults/heatmap_11_1024x1024.png)

## Usage

1. Install dependencies: `pip install -r requirements.txt`
2. [Command to run U-Net on sample data]
3. [Command to run VGG on sample data]

## Data note

Only sample images are included. The full dataset belongs to the Wood Ecology Lab, and samples are shared here for demonstration only.

## Contact

James Gibson | kommod57@gmail.com
