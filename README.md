# Swedish Leaf Classifier

Classifies a photo of a leaf into one of 5 classes (Leaf 0 .. Leaf 4).
Built only with **classic image processing + hand-made features + traditional machine learning**.
No deep learning.

```
image -> gray -> resize -> (noise) -> denoise -> segment the leaf -> 160 features -> scale -> model -> class
```

## 1. Project structure

```
project_cv/
  data/swedish_leaf/
    Train/Leaf 0 .. Leaf 4/      185 training images
    Test/Leaf 0 .. Leaf 4/       45 test images (9 per class)
  src/
    01_io_utils.py       load / save images, grayscale, resize, histogram
    02_filters.py        noise (Gaussian, salt & pepper) and filters (mean, Gaussian, median, manual 3x3)
    03_segmentation.py   global, Otsu, adaptive threshold and region growing
    04_morphology.py     erosion, dilation, opening, closing, fill holes, boundaries
    05_shape_edges.py    largest component, convex hull, skeleton, hit-or-miss, Sobel, Prewitt, Canny
    06_features.py       chain code, geometry, GLCM, SIFT -> 160 numbers per image
    07_pipeline.py       connects files 01 to 06 into one pipeline (used by training AND the app)
    08_train_eval.py     trains and compares the models, saves the best one
    09_app.py            Streamlit GUI
  outputs/               created by file 08 (results.csv, ablation.csv, confusion_matrix.csv, leaf_model.joblib)
```

Every processing step is its own small function (clear input and output).
All grayscale images and binary masks are `uint8` with values 0..255.

## 2. How to run

Install the packages once:

```
pip install opencv-python numpy scipy scikit-image scikit-learn joblib pandas streamlit
```

Run these two commands from the `project_cv` folder, with the same Python environment:

```
python src/08_train_eval.py                 # 1) train (about a minute), creates the outputs folder
python -m streamlit run src/09_app.py       # 2) open the GUI
```

Use `python -m streamlit` (not just `streamlit`): it makes sure Streamlit runs with the same Python
that has your packages. Run step 1 again whenever you change the code, so the saved model matches it.

## 3. The pipeline step by step

1. **Load** the image (works with Arabic folder names, 16-bit images and alpha channels).
2. **Grayscale** and **resize** to 192 x 192 keeping the aspect ratio. The free space is filled with the
   median of the border pixels (a "letterbox"), so the leaf shape is not squeezed.
3. **Noise (optional, for testing robustness):** Gaussian (sigma 20) or salt & pepper (3% + 3%).
   The noise is reproducible: the seed comes from the image name.
4. **Denoise:** median filter 5 x 5 (default) or Gaussian filter.
5. **Segmentation:** Otsu threshold (it picks the threshold from the histogram by itself).
6. **Clean the mask:** opening, closing, fill holes, keep the largest component = the leaf.
7. **Features:** 160 numbers from the smoothed gray image and the leaf mask.
8. **Classify:** scale the features, apply the group weights, predict with the best model.

## 4. The 160 features

| Group | Count | What it describes |
|---|---|---|
| Chain code histogram | 8 | how often the boundary moves in each of 8 directions |
| Differential chain code histogram | 8 | the same on the change between moves (the turns of the boundary) |
| Geometry | 6 | area, perimeter, circularity, aspect ratio, solidity, extent |
| GLCM texture | 10 | texture inside the leaf only: contrast, homogeneity, energy, correlation, entropy (mean and std over 4 directions) |
| SIFT | 128 | average SIFT descriptor of the key points found inside the leaf |

## 5. The tricks we used (and why)

- **Letterbox resize** instead of squeezing: the aspect ratio of a leaf is a useful feature.
- **Otsu** instead of a fixed threshold: it adapts to every image. Adaptive threshold and region growing
  are shown in the app for comparison.
- **Median denoise** by default: it removes salt & pepper noise completely. The Gaussian filter spreads it.
- **Minimum leaf size (10% of the image):** a blank or noisy image is reported as "no leaf found"
  instead of giving a random class.
- **Scaler fitted on the train set only**, then applied to the test set (no information leaks from the test).
- **Feature group weighting:** after scaling, each column is divided by the square root of the number of
  columns in its group. Without it, SIFT (128 of 160 columns) dominates the distance used by the SVM and
  hides the shape features. With it, the 5 groups count equally. SIFT stays in training with all 160 features.
  Test accuracy of the SVM went from 0.889 to 1.000 on clean images.
- **Model chosen by cross-validation** on the train set (5 folds), never by the test set.
- **The SVM tunes C and gamma** inside the train set only (grid search).
- **Same pipeline code for training, testing and the app** (file 07), so they can never differ.
- **Ablation table** (`outputs/ablation.csv`): shows how much each feature group helps alone or when removed.

## 6. Models

| Model | Notes |
|---|---|
| SVM (RBF) | C and gamma searched by grid search |
| Logistic Regression | simple linear baseline |
| Random Forest | 200 trees, not sensitive to feature scale |

The best one by cross-validation is saved in `outputs/leaf_model.joblib` and used by the app.

## 7. Results (test set, 45 images)

| Model | Clean | Gaussian noise | Salt & pepper noise |
|---|---|---|---|
| SVM (RBF) | 1.000 | 0.889 | 0.978 |
| Logistic Regression | 0.933 | 0.800 | 0.933 |
| Random Forest | 0.933 | 0.822 | 0.867 |

Precision, recall, F1, the cross-validation scores and the confusion matrix are in `outputs/`.

## 8. The GUI

Upload a leaf image. The app shows the predicted class with its confidence, the leaf outlined in green,
and every processing step: preprocessing, the 4 segmentation methods, mask cleaning, boundaries / convex hull /
skeleton, Sobel / Prewitt / Canny edges, and the chain code. The sidebar can add noise and choose the denoise filter.

## 9. Limitations

- Tested on one dataset only (Swedish Leaf).
- Accuracy drops with strong Gaussian noise.
- Equal group weights are a simple choice, not an optimized one.
