# Human Activity Pattern Clustering

Machine Learning Course Project - Helwan National University
Faculty of Computers and Information Technology (Fall 2026/2027)

## Project Description
Grouping human activities (walking, walking upstairs, walking downstairs, sitting, standing, laying)
from smartphone accelerometer and gyroscope data (UCI HAR dataset) using unsupervised learning (clustering).

## Team Members
- Mariam Ebrahim Elsayed (Team Leader)
- Malak Ahmed Hamza Saleh
- Haya Mahmoud Mohamed
- Eyad Waleed Hamed Orabi
- Momen Ahmed Ibrahim
- Jana Tamer Farouk

## Project Structure
- notebooks/01 to 08: data loading, EDA, cleaning, scaling, PCA, clustering models, hierarchical + DBSCAN, bonus
- data/: the dataset at each stage
- app.py: Streamlit GUI (bonus)

## Results (6 clusters, UCI HAR)
- PCA + K-Means (baseline): accuracy 58.8%, ARI 0.347, NMI 0.502
- UMAP + GMM (best): accuracy 74.3%, ARI 0.557, NMI 0.653
- Accuracy is computed with a one-to-one match between clusters and activities. The labels are used only for evaluation.

## How to run the GUI
    pip install streamlit umap-learn
    streamlit run app.py
