# Patho-ViT: Pathology-Guided Transformers for Explainable Retinal OCT Diagnosis

Most deep learning models for retinal OCT give you a disease label and nothing else, which is hard to trust in a clinical setting. This project tries to fix that. The model predicts the disease and also predicts five clinically meaningful biomarkers (Drusen, ME, DRIL, MNV and MH), with an attention map for each one showing which part of the scan it used.

The final model, Patho-SwinMemory, is built on a Swin-Tiny backbone and is compared against a standard ViT-Small baseline and two intermediate ablations on the OCTDL dataset. The whole pipeline, from preprocessing to evaluation and plots, is in one notebook: DL_FINAL_GIT.ipynb.

## Contents

1. Motivation
2. Dataset
3. Preprocessing
4. Model architecture
5. Training setup
6. Results
7. Figures
8. Limitations
9. How to run
10. Repository layout
11. Authors

## Motivation

Retinal diseases like age-related macular degeneration (AMD), diabetic macular edema (DME) and retinal vein occlusion (RVO) are diagnosed from OCT scans, and each disease has characteristic biomarkers in the scan. A standard classifier ignores this structure. It also struggles because the data is heavily imbalanced: in our training set there are 773 AMD scans but only 19 RAO scans.

We wanted a model that reasons about biomarkers the way a clinician would, that handles the long-tailed class distribution better than a plain classifier, and that gives some visual evidence for what it predicts.

## Dataset

We use OCTDL (Optical Coherence Tomography Dataset for Image-Based Deep Learning Methods), which has seven classes: AMD, DME, ERM, NO (normal), RAO, RVO and VID. The images are not included in this repo. Download the dataset from its original source and put it in your Google Drive. The notebook searches your Drive for OCTDL_labels.csv, so the folder name is flexible.

Training set class counts: AMD 773, DME 92, ERM 113, NO 220, RAO 19, RVO 79, VID 50.

Biomarker labels are parsed from the condition column of the label file. A biomarker counts as present, absent, or unobserved (when the annotation is missing). Unobserved labels are masked out of the loss rather than treated as negatives. Suspected MNV is counted as MNV.

Splitting is done at patient level using a stratified group split, in two stages: first the test set is held out, then validation is carved out of what remains. The notebook asserts that no patient appears in more than one split, so there is no leakage between train, validation and test.

## Preprocessing

OCT scans contain a lot of empty background, and the retina occupies a thin horizontal band. Our preprocessing does this for every scan:

1. Convert to grayscale and average along each row to get a vertical intensity profile.
2. Smooth the profile and find the brightest row in the middle 60 percent of the image, which corresponds to the hyperreflective RPE layer.
3. Crop a band of 120 pixels above and 80 pixels below the RPE, keeping the full width of the scan.
4. Scale the crop to fit inside 224x224 without distorting the aspect ratio, and pad symmetrically with black.

Keeping the full width matters because lesions can sit at the edges of a scan, and a center crop would cut them off. Training uses a random horizontal flip and ImageNet normalization. Evaluation uses normalization only.

## Model architecture

Patho-SwinMemory has five parts.

Backbone. A pretrained Swin-Tiny from timm. We take the patch tokens from the third stage (384 dimensional) rather than the final pooled output, so that there is still spatial information to attend over.

Biomarker queries. Five learnable query vectors, one per biomarker, probe the patch tokens through a cross-attention block with 6 heads. The attention weights from this step are what we plot as heatmaps, and each refined query is also used to predict whether its biomarker is present.

Clinical graph layer. A single graph convolution layer lets the five biomarker embeddings share information. The adjacency matrix is not hand-set. It is computed from the training data by looking at which diseases each biomarker appears with, and taking the cosine similarity of those profiles. Biomarkers that show up in the same diseases end up more strongly connected.

Contextual fusion. The global image token (the mean of the patch tokens) attends to the refined biomarker embeddings in a second cross-attention block. The result is added back through a learnable gate that starts at 0.1, so the model starts close to the plain backbone and learns how much biomarker context to use.

Episodic memory classifier. The disease head blends two paths. One is an ordinary linear classifier. The other looks up the feature in a memory bank of 16 slots per class, using cosine similarity with a temperature of 0.1, and converts the retrieved class probabilities into logits. A learnable gate, initialised at 0.2 before the sigmoid, mixes the two. During training each slot is updated with a moving average of 0.85 old and 0.15 new features, writing to slots in round-robin order. The idea is that rare classes get stable prototypes that the model can compare against.

Losses. The disease loss is a logit-adjusted cross entropy, which shifts the logits by the log of the class prior to counter the imbalance. The biomarker loss is a masked binary cross entropy that only counts observed labels. The total loss is the disease loss plus 0.05 times the biomarker loss.

## Training setup

Baseline ViT-S: vit_small_patch16_224, 20 epochs, AdamW, learning rate 1.5e-5, weight decay 1e-4, cosine annealing.

Plain Swin-Tiny baseline: 16 epochs.

Patho-SwinMemory: 24 epochs, AdamW with cosine annealing. The backbone uses a learning rate of 1.5e-5 with weight decay 1e-4, and all new modules (queries, attention blocks, GCN, classifiers) use 8e-5 with weight decay 1e-3. Gradients are clipped to a norm of 1.0. The best checkpoint is chosen on validation performance.

Batch size is 32 everywhere and the random seed is 42. We ran everything on a Colab T4 GPU.

## Results

All numbers are on the held-out test set of 408 images from patients not seen in training.

Ablation, reported as top-1 / 7-class balanced accuracy / 7-class macro-F1:

M1, standard ViT-S: 85.78 / 77.23 / 66.61
M2, standard Swin-Tiny: 87.50 / 80.48 / 69.27
M3, Patho-Swin with a linear head (no episodic memory): 90.20 / 84.10 / 72.46
M4, Patho-SwinMemory (full model): 89.46 / 83.57 / 74.81

Adding the biomarker queries and the clinical graph gives the largest gain over the plain backbones (M2 to M3). Episodic memory then gives the best macro-F1, which is the metric most sensitive to the rare classes, while top-1 and balanced accuracy are slightly lower than M3.

Per-class F1 on the test set, ViT-S baseline versus Patho-SwinMemory: AMD 0.94 vs 0.96, DME 0.64 vs 0.73, ERM 0.66 vs 0.78, NO 0.81 vs 0.85, RAO 0.25 vs 0.50, RVO 0.55 vs 0.74, VID 0.82 vs 0.67. The biggest improvements are on DME, ERM and RVO. VID is the one class where the baseline did better.

Biomarker detection ROC-AUC for Patho-SwinMemory: Drusen 81.85, ME 97.45, DRIL 92.49, MNV 94.64, MH 93.25.

Significance. We ran a 1,000-iteration bootstrap comparing Patho-SwinMemory with the ViT-S baseline. Balanced accuracy improved by 6.91 points (p = 0.046) and macro-F1 by 7.35 points (p = 0.058). Both 95 percent confidence intervals include zero, so the gains are consistent in direction but not conclusive on a test set this small.

## Figures

Normalized confusion matrix on the test set for the Patho-Swin model (M3). RAO is classified perfectly and AMD is above 94 percent. RVO is the weakest class and is mostly confused with DME.

![Confusion matrix](images/confusion_matrix_m3.png)

Biomarker attention maps (from M3). Each row is a test scan and each column after the first is one biomarker query, with the attention laid over the scan and the predicted probability on top. On these AMD scans the MNV query fires with high probability and its attention sits on the lesion region.

![Biomarker attention heatmaps](images/biomarker_heatmaps.png)

t-SNE of test features for M3 (left) and M4 (right). Classes are somewhat better separated with episodic memory, though the rare classes are few and scattered, so this plot should not be over-read.

![t-SNE comparison](images/tsne_comparison.png)

## Limitations

The test set has only 1 RAO scan and 11 VID scans, so metrics for those classes are very noisy. The RAO F1 in particular rests on a single image. The bootstrap confidence intervals are wide for the same reason.

M3 matches or beats M4 on top-1 and balanced accuracy, so the benefit of episodic memory shows up mainly in macro-F1 and should be treated as modest.

The attention maps are qualitative. We have not validated them against clinician annotations of lesion location. The confusion matrix and heatmaps shown here come from M3, not the final M4 model.

Results come from a single run with one seed and one patient-level split, with no cross-validation. Everything is evaluated on one dataset (OCTDL), so we do not know how it transfers to other scanners or hospitals.

## How to run

The notebook was written for Google Colab with a GPU, since it mounts Google Drive to read the dataset.

1. Upload the OCTDL dataset to your Google Drive.
2. Open DL_FINAL_GIT.ipynb in Colab and set the runtime to GPU.
3. Run the cells in order. The first cell installs timm if needed and mounts Drive. Note that one cell in the preprocessing section is a fixed version of the one before it that searches Drive recursively, so if the first preprocessing cell reports no images, run the fixed one.

To run locally instead, install the requirements, remove the google.colab drive mount in the first cell, and change DATASET_ROOT in the second cell to your local dataset path. The /content paths used for manifests and checkpoints also need to point to a local folder.

    pip install -r requirements.txt
    jupyter notebook DL_FINAL_GIT.ipynb

Checkpoints are saved as best_standard_vit.pt and best_patho_swin_memory.pt. They are not committed to the repo because of their size. If best_standard_vit.pt already exists the notebook skips retraining the baseline.

## Repository layout

    DL_FINAL_GIT.ipynb     full pipeline: preprocessing, training, ablations, plots
    requirements.txt       Python dependencies
    .gitignore             excludes checkpoints, data and caches
    images/                result figures used in this README

## Authors

Gautham T, Ishwarya Murugesan, Meghana Kotharu, Aryan
Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore
