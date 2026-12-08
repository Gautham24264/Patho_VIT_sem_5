# Patho-ViT

Pathology-guided vision transformers for explainable retinal disease diagnosis on OCT images (OCTDL dataset).

The notebook (DL_FINAL_GIT.ipynb) compares a standard ViT-Small baseline against Patho-SwinMemory, which uses a Swin-Tiny backbone with five biomarker query tokens, a GCN over the biomarkers and an episodic memory module.

## Dataset

OCTDL, 7 disease classes, split at patient level to avoid leakage. Download it separately and update the data path in the first cells of the notebook. The dataset is not included in this repo.

## Results (test set, 408 images)

Standard ViT-S: top-1 85.78, balanced accuracy 77.23, macro-F1 66.61
Patho-SwinMemory: top-1 89.46, balanced accuracy 83.57, macro-F1 74.81

Biomarker ROC-AUC ranges from 81.85 to 97.45 percent.

## Running it

pip install -r requirements.txt
jupyter notebook DL_FINAL_GIT.ipynb

A GPU is strongly recommended (Colab or Kaggle works fine).

## Authors

Gautham T, Ishwarya Murugesan, Meghana Kotharu, Aryan
Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore
