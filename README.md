# Cardiovascular Image Classification — College Project

A college research portfolio with two image-classification components.

| Component | Approach | Folder |
| --- | --- | --- |
| ECG images | MobileNetV2 training and a local Flask demo | [ecg](ecg/README.md) |
| Retinal images | MobileNetV2 training and a local Flask demo | [retinal](retinal/README.md) |

Each component has its own training script, requirements, research notebook and setup guide. The example pipelines are separate classifiers. The available retinal code does not establish cardiovascular disease prediction from retinal images.

## Research limitations

This is an educational prototype, not a medical device. Outputs must not be used for diagnosis or treatment. Original patient images, model weights, private credentials and logs are excluded. Use appropriately licensed, de-identified data and separate patients across training and validation. Historical results have not been independently reproduced.

The cleaned example scripts were syntax checked. Full training and clinical validation have not been performed.
