# Limitations

## Medical use

This is a student project. It is not approved, clinically tested or suitable for diagnosis.

## Data

- **Narrow population.** All images are of children aged one to five from one medical centre. Performance on adults, other hospitals or other machines is unknown.
- **Tiny validation split.** With 16 images, one mistake moves accuracy by about 6 points. It cannot guide choices such as when to stop training.
- **Repeated patients.** Some patients have several images. The provided training and validation folders were not checked for shared patients.

## Models

- **Two answers only.** Any other condition is still labelled normal or pneumonia.
- **No X-ray check.** The app will score a holiday photo.
- **Uncalibrated scores.** A score of 90% does not mean a 90% chance of pneumonia.
- **Untuned threshold.** The 0.5 cut-off was never optimised. Both models lean towards false alarms.

## Heatmaps

Grad-CAM shows coarse regions: 28 × 28 cells for the CNN and 7 × 7 for ResNet50. A bright region influenced the model. It does not show where disease is, and it can highlight something irrelevant such as text on the image.

## Software

- Trained weights are not included, so predictions do not work until you train the models.
- The API uses Flask's development server and has no login or rate limits. Run it only on your own computer.
