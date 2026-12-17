# First Machine Learning Classifier — Titanic Survival (InternCircle Project 04)

A decision-tree classifier (scikit-learn) that predicts Titanic survival from `pclass`, `sex`, `age`, `fare`,
evaluated against a majority-class baseline.

## Run it
```bash
pip install jupyter pandas numpy matplotlib seaborn scikit-learn
jupyter notebook Titanic_Decision_Tree_Classifier.ipynb   # then Kernel > Restart & Run All
```
Or upload the notebook to Google Colab (no install needed). Internet is required once to download the dataset.

## What the notebook covers (maps to the guide's 8 steps)
1. Prediction defined in a sentence  2. Data prep (dropna, sex -> 0/1)  3. Stratified 80/20 split
4. Baseline (manual + DummyClassifier)  5. DecisionTreeClassifier(max_depth=4)  6. Accuracy + confusion matrix explained
7. Depth 1-12 train vs test plot, overfitting explained (+ 5-fold CV check)  8. Feature importances, write-up, limitations
Plus an optional LinearRegression/MSE demo.

## Results (random_state=42)
Baseline 0.594 | Test accuracy 0.797 | CV accuracy 0.793 ± 0.018 | Top feature: sex (0.55)

## Submitting
Upload the notebook to Google Drive or GitHub, set "anyone with the link can view", and paste the link in My Tasks.
