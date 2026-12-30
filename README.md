# Skin Disease Classifier

A web app that looks at a photo of a skin condition and predicts which of five diseases it most resembles. It uses an **EfficientNetV2-S** deep learning model, a **Flask** backend and a simple web page.

> **Note:** This is a preliminary test.

## Supported diseases

1. **Acne:** hair follicles become clogged with oil and dead skin cells.
2. **Melanoma:** a serious skin cancer that develops in the cells that give skin its color.
3. **Psoriasis:** an autoimmune condition that makes skin cells build up quickly, forming scales and itchy patches.
4. **Rosacea:** a chronic condition that causes redness and visible blood vessels, usually on the face.
5. **Vitiligo:** the skin loses its pigment cells, leaving discolored patches.

The model always picks one of these five, even for healthy skin or an unrelated photo.

## Results

Measured on 376 test images that were not used for training:

| Disease | Precision | Recall |
|---|---|---|
| Acne | 77% | 71% |
| Melanoma | 85% | 89% |
| Psoriasis | 88% | 83% |
| Rosacea | 71% | 85% |
| Vitiligo | 94% | 83% |

**Overall accuracy: 82%.** Always guessing the most common class would score 22%.

*Precision* is how often a prediction of that disease is correct. *Recall* is how many of the real cases the model found.

![Confusion matrix](reports/confusion_matrix.png)

Full numbers are in [reports/metrics.json](reports/metrics.json).

## Setup

Tested with Python 3.10 on an Apple Silicon Mac.

```bash
git clone https://github.com/Esheta08/Skin-Disease-Identification-Using-DL.git
cd Skin-Disease-Identification-Using-DL
python -m venv .venv
source .venv/bin/activate
pip install tensorflow==2.16.2 keras==3.11.3 flask==3.1.2 scikit-learn==1.7.2 matplotlib==3.10.7 pillow==12.0.0 numpy==1.26.4 notebook
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

## Train the model

The trained model (`Skin_Diseases.h5`) is not included in this repository, so train one before starting the app.

1. Arrange your images with one folder per disease. The dataset is not included either.

   ```text
   data/
     Acne/
     Melanoma/
     Psoriasis/
     Rosacea/
     Vitiligo/
   ```

   Folders already divided into `train/` and `test/` also work. The script pools them and makes its own split.

2. Run the training script:

   ```bash
   python train.py --data data
   ```

The script removes duplicate photos, splits the rest into 70% training, 15% validation and 15% test, and trains in two stages: first a new output layer, then the upper layers of EfficientNetV2-S. It saves the model as `Skin_Diseases.h5`, backing up any existing one, and writes the test results to `reports/`.

Run `python train.py --help` to see all options.

## Run the app

1. Start Jupyter from the project folder:

   ```bash
   jupyter notebook Applet.ipynb
   ```

2. Run all cells. The cell that starts the server keeps running while the app is in use.
3. Open http://127.0.0.1:5000, choose a `.jpg`, `.jpeg` or `.png` photo (up to 5 MB) and click **Run Deep Learning Inference**.

## How it works

1. The page previews the photo and sends it to the Flask server without reloading.
2. The server resizes it to 224×224 and runs the model.
3. The server deletes the uploaded photo and returns the top prediction, its confidence and the score for every disease as JSON. The page shows the top prediction and its confidence.

A high confidence score does not guarantee a correct prediction.

## Project structure

| Path | Purpose |
|---|---|
| `Applet.ipynb` | Loads the model and runs the Flask app |
| `train.py` | Trains and evaluates the model |
| `templates/`, `static/` | Web page, styles and JavaScript |
| `reports/` | Test metrics and confusion matrix |

## Known limitations

- The training photos are small, and some are irrelevant or poor examples, which likely limits accuracy.
- Duplicate photos are removed, but different photos of the same patient can't be detected, so real-world accuracy may be lower than the test result.
- The app runs on Flask's development server and is meant for local use only.
