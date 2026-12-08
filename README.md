# Patho-ViT: Pathology-Guided Transformers for Explainable Retinal OCT Diagnosis

This repo has the code for our work on classifying retinal diseases from OCT scans in a way that can be explained. Instead of only predicting a disease, the model also predicts five retinal biomarkers and shows where in the scan it looked for each one.

The final model, Patho-SwinMemory, is compared against a standard ViT-Small baseline on the OCTDL dataset. Everything lives in one notebook, DL_FINAL_GIT.ipynb.

## What the model does

The backbone is a pretrained Swin-Tiny. On top of it there are five learnable query tokens, one each for Drusen, ME, DRIL, MNV and MH. Each query attends over the image features with cross-attention, so it learns to look at the region relevant to its biomarker. A graph convolution layer then lets the biomarker features talk to each other, using an adjacency matrix built from how often the biomarkers appear together with each disease in the training data.

The disease prediction comes from an episodic memory classifier that keeps a bank of 16 prototype slots per class, which helps with the rare classes. Training uses a logit-adjusted cross entropy loss for the class imbalance and a masked BCE loss for the biomarkers, so scans where a biomarker was not annotated do not count against it.

## Dataset

We use OCTDL (Optical Coherence Tomography Dataset for Image-Based Deep Learning Methods), with seven classes: AMD, DME, ERM, NO, RAO, RVO and VID. The data is not included here. Download it from the original source and put it in your Google Drive. The notebook searches your Drive for OCTDL_labels.csv, so the exact folder is flexible.

Splits are done at patient level (stratified group split, 60/20/20 train, val, test) and the notebook asserts that no patient shows up in more than one split. Scans are preprocessed by finding the RPE layer, cropping a band around it, and resizing to 224x224 with padding so the full width of the scan is kept.

## Results

Test set, 408 images, patient-level split.

Standard ViT-S baseline: top-1 accuracy 85.78, balanced accuracy 77.23, macro-F1 66.61
Patho-SwinMemory: top-1 accuracy 89.46, balanced accuracy 83.57, macro-F1 74.81

Biomarker ROC-AUC for Patho-SwinMemory ranges from 81.85 to 97.45 percent across the five biomarkers. The notebook also runs an ablation (ViT-S, plain Swin-Tiny, Patho-Swin without memory, and the full model) and a 1,000-iteration bootstrap test on macro-F1 and balanced accuracy.

## How to run

The notebook was written for Google Colab with a GPU, since it mounts Google Drive to read the dataset.

1. Upload the OCTDL dataset to your Google Drive.
2. Open DL_FINAL_GIT.ipynb in Colab and set the runtime to GPU.
3. Run the cells in order. Cell 1 installs timm if needed and mounts Drive.

To run locally instead, install the requirements, remove the google.colab drive mount in the first cell, and change DATASET_ROOT in the second cell to your local path. The /content paths also need to be changed to a local folder.

    pip install -r requirements.txt
    jupyter notebook DL_FINAL_GIT.ipynb

Training takes 20 epochs for the ViT-S baseline and 24 for Patho-SwinMemory, using AdamW with cosine annealing and batch size 32. The random seed is fixed to 42. Checkpoints are saved as best_standard_vit.pt and best_patho_swin_memory.pt, and these are not committed because of their size.

## Outputs

Running the notebook produces a normalized confusion matrix, biomarker attention heatmaps over example scans, and a t-SNE plot comparing the latent space with and without episodic memory. They are saved as confusion_matrix_m3.png, biomarker_heatmaps.png and tsne_comparison.png.

## Authors

Gautham T, Ishwarya Murugesan, Meghana Kotharu, Aryan
Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore
