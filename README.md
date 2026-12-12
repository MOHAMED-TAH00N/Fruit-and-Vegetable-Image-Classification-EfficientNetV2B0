# Fruit and Vegetable Image Classification with EfficientNetV2B0

This notebook builds an image classifier for fruit and vegetable categories using transfer learning with TensorFlow's EfficientNetV2B0.

## Objective and Dataset

The task is multi-class image classification. The notebook downloads the [Fruit and Vegetable Image Recognition dataset](https://www.kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition) from Kaggle and loads its training, validation, and test folders.

## Technologies

Python, TensorFlow/Keras, and the notebook helper functions downloaded from the TensorFlow Deep Learning repository.

## Method

1. Load and inspect the directory-based image dataset.
2. Resize images to 224 × 224 and prepare TensorFlow datasets.
3. Add data augmentation and a classification head to an EfficientNetV2B0 feature extractor.
4. Train with the backbone frozen, then fine-tune part of the backbone.
5. Evaluate the models and plot training history.

## Results and Evaluation

The saved notebook output reports **93.04% accuracy** after fine-tuning (loss: 0.216) on the notebook's test dataset. The same dataset is also passed as validation data during training, so treat this as a notebook-reported result rather than an independent final estimate.

## Run

The notebook was authored for a GPU-enabled Google Colab environment and downloads data from Kaggle. Open `EfficientNetV2B0_Model (1).ipynb`, configure Kaggle access when prompted, and run cells in order. The notebook also downloads `helper_functions.py` automatically. TensorFlow and `opendatasets` are required.