# HW4 Execution Plan

## Goal
Deliver one clean, reproducible `ipynb` that covers all required HW4 parts:
1. ML pipelines
2. Imbalanced data handling
3. VAE
4. GAN (MNIST)
5. Diffusion model
6. XAI

Also ensure every notebook cell explains:
- Why this step is done
- What insight was gained

## Working Principles
- Keep experiments focused and computationally reasonable.
- Use fixed random seeds for reproducibility.
- Prefer clear comparisons (tables/plots) over excessive training.
- Reuse datasets/models from previous assignments where requested.

## Proposed Project Structure
```text
ADS_HW4/
  ADS_HW4.md
  plan.md
  hw4.ipynb
  src/
    data_utils.py
    pipelines.py
    imbalance.py
    vae.py
    gan.py
    diffusion.py
    xai.py
  artifacts/
    models/
    figures/
    tables/
```

## Execution Order

## Phase 0: Setup and Notebook Skeleton
- [ ] Create `hw4.ipynb` with sections matching Parts 1-6 (+ optional bonus).
- [ ] Add global config cell: imports, seed, device, paths.
- [ ] Add evaluation helpers: classification report, confusion matrix, ROC-AUC/F1 (as applicable).
- [ ] Add markdown template per section: objective, method, observations, takeaway.

Deliverable:
- Notebook skeleton ready with consistent style and explanation blocks.

## Phase 1: Part 1 - ML Pipelines

### 1A. Data Cleaning Pipeline (Pandas)
- [ ] Load Assignment 2/3 dataset with class imbalance.
- [ ] Implement validation/cleaning functions (types, null checks, outlier handling, duplicate handling).
- [ ] Chain steps via `pandas.pipe`.

### 1B. Preprocessing Pipeline (Scikit-learn)
- [ ] Build `ColumnTransformer` + `Pipeline`.
- [ ] Numerical branch: imputation + scaling.
- [ ] Categorical branch: imputation + encoding.

### 1C. Missing Data Strategies
- [ ] Compare imputation: mean, median, KNN, iterative.
- [ ] Keep classifier fixed while changing only imputer.
- [ ] Report metrics in one comparison table.

### 1D. End-to-End Pipeline
- [ ] Attach classifier to preprocessing pipeline.
- [ ] Train/test as single unit.
- [ ] Save and reload with `joblib`.
- [ ] Verify loaded pipeline reproduces predictions.

Deliverables:
- Code + table comparing imputation strategies.
- Saved pipeline artifact.

## Phase 2: Part 2 - Handling Imbalanced Data
- [ ] Use Assignment 1 imbalanced dataset.
- [ ] Define baseline model and baseline metrics first.

### 2A. Random Undersampling
- [ ] Try at least two undersampling ratios.
- [ ] Compare performance vs baseline.

### 2B. Random Oversampling
- [ ] Try at least two oversampling ratios.
- [ ] Compare with undersampling.

### 2C. SMOTE
- [ ] Implement SMOTE and explain synthetic sample generation briefly.
- [ ] Compare with random oversampling.

### 2D. Cost-Sensitive Learning
- [ ] Compute class weights.
- [ ] Train weighted classifier.
- [ ] Compare with sampling methods.

Deliverables:
- Unified results table (Precision/Recall/F1, macro and minority-class focus).
- Short analysis of trade-offs (recall vs precision, overfitting risk).

## Phase 3: Part 3 - Variational Autoencoder (VAE)
- [ ] Choose image dataset (e.g., MNIST/Fashion-MNIST/CIFAR10 subset).
- [ ] Implement encoder, reparameterization trick, decoder, VAE loss.
- [ ] Train baseline VAE with limited epochs.

### KL-Divergence Weight Study
- [ ] Sweep beta values (e.g., `0.5, 1, 4`).
- [ ] Compare image quality and latent disentanglement behavior.

### Latent Space Sampling
- [ ] Interpolate between two latent vectors.
- [ ] Visualize generated interpolation grid.

Deliverables:
- Reconstruction samples + generated samples + interpolation figure.
- Table/notes on beta impact.

## Phase 4: Part 4 - GAN (MNIST)
- [ ] Implement generator network.
- [ ] Implement discriminator network.
- [ ] Implement adversarial training loop (BCE or hinge-style objective).
- [ ] Save generated samples at multiple epochs.

Discussion to include:
- [ ] Why mode collapse can happen.
- [ ] Why no formal guarantee that collapse must occur.

Deliverables:
- Epoch-wise sample visualization.
- Short stability notes (loss behavior, sample diversity).

## Phase 5: Part 5 - Diffusion Models
- [ ] Implement a simple DDPM training pipeline.
- [ ] Implement linear and cosine noise schedules.
- [ ] Train both settings under comparable conditions.
- [ ] Generate sample grids.

Comparison to include:
- [ ] Diffusion vs GAN on output quality, diversity, and training stability.

Deliverables:
- Schedule comparison visuals.
- Diffusion vs GAN comparison table with concise conclusions.

## Phase 6: Part 6 - Explainable AI (XAI)
- [ ] Reuse Assignment 3 convolutional model.

### Visual Explanations
- [ ] Implement Grad-CAM.
- [ ] Generate heatmaps for correctly classified and misclassified cases.

### Model-Agnostic Methods
- [ ] Use SHAP (summary + waterfall for selected samples/features).
- [ ] Use LIME.
- [ ] Add superpixel-based explanation method.
- [ ] Use ELI5 (or closest compatible explanation view).
- [ ] Add feature importance visualization.

### Misclassification Analysis (at least 3 images)
- [ ] For each image: focused regions/features, likely error cause, suggested improvements.

Deliverables:
- XAI visual panels.
- 3-case misclassification analysis table.

## Phase 7: Final Integration and Quality Checks
- [ ] Ensure each code cell has explanatory markdown before/after it.
- [ ] Ensure all figures/tables are labeled and interpreted.
- [ ] Remove dead code and long irrelevant logs.
- [ ] Run notebook top-to-bottom to verify reproducibility.
- [ ] Confirm saved models/artifacts are referenced correctly.

Submission checklist:
- [ ] Final `hw4.ipynb`
- [ ] GitHub repository link
- [ ] Colab link (if used, with open access)
- [ ] Optional supporting `.py` modules

## Optional Bonus Plan (If Time Allows)
- [ ] Pick one dataset and execute full chain:
  cleaning -> pipeline -> imbalance handling -> generative model -> XAI
- [ ] Add before/after comparison at each stage.
- [ ] Summarize trade-offs and limitations.

## Suggested Time Split
- Part 1: 20%
- Part 2: 15%
- Part 3: 20%
- Part 4: 15%
- Part 5: 15%
- Part 6: 15%

## Minimum Acceptance Criteria
- All mandatory parts implemented and explained.
- At least one clear quantitative comparison per major section.
- Required discussion questions answered.
- Notebook is readable, reproducible, and interpretation-focused.
