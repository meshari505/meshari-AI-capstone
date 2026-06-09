# Capstone Project Report — Titanic Survival Prediction

**Student:** Meshari
**Course:** Machine Learning, Deep Learning & NLP Applications
**Dataset:** Titanic (Kaggle)

---

## 1. Introduction

I chose the Titanic dataset because it is a classic problem that lets me practise the full machine-learning workflow on tabular data: cleaning, encoding, training, and comparing models. The goal of the project is to predict whether a passenger survived the sinking of the Titanic (1 = survived, 0 = died) based on personal information such as age, sex, ticket class, and fare.

## 2. Dataset Description

The dataset contains 891 rows and 12 columns. Each row represents one passenger. The target variable is `Survived` (binary). The main features I used are `Pclass` (ticket class), `Sex`, `Age`, `SibSp` (siblings/spouses aboard), `Parch` (parents/children aboard), `Fare`, and `Embarked` (port of embarkation).

The classes are slightly imbalanced — about 38% of the passengers survived and 62% died — but the imbalance is mild, so accuracy is still a fair main metric. I also report F1-score to be safe. The data has missing values in `Age` (~20%), `Cabin` (mostly empty), and a couple of rows in `Embarked`. I filled missing ages with the median, missing embarked values with the most common port, and dropped `Cabin`, `Name`, `Ticket`, and `PassengerId` because they were either mostly missing or not useful as raw features.

## 3. Models Used

I trained three classical machine-learning models on the cleaned data, after splitting it into 80% training and 20% testing (stratified) and scaling the features with `StandardScaler`.

The first model was **Logistic Regression** — a simple linear classifier that works well as a baseline. The second was **Random Forest** with 200 trees, which handles non-linear relationships and feature interactions naturally. The third was **K-Nearest Neighbors (k=7)**, which classifies a point by looking at the labels of its closest neighbours in feature space.

In typical runs on the Titanic dataset, Random Forest scored the highest F1-score (around 0.78), Logistic Regression came second (around 0.75), and KNN was the weakest of the three (around 0.71). I picked Random Forest as the best classical model because it gave the best F1 and was also the most stable across different random seeds.

## 4. Neural Network

I built a small feed-forward neural network in Keras with two hidden Dense layers (64 and 32 neurons, ReLU activation), each followed by a Dropout layer with rate 0.3 to fight overfitting. The output layer is a single neuron with sigmoid activation for binary classification. I trained the model for 30 epochs with the Adam optimizer and binary cross-entropy loss, using 20% of the training data as a validation set.

Looking at the training curves, the training loss kept decreasing while the validation loss flattened out after roughly 15 epochs — which is the point where the model starts to memorise the training data. The Dropout layers helped keep the gap between training and validation accuracy small.

## 5. Results & Comparison

All four models scored in a similar range on the test set, with F1-scores roughly between 0.71 and 0.78. Random Forest was the strongest overall, while the neural network was roughly tied with Logistic Regression. This makes sense: the Titanic dataset is small (~900 rows) and mostly tabular, and neural networks usually need much more data to clearly beat ensemble methods like Random Forest on this kind of problem. The neural network also took noticeably longer to train.

If I were submitting a single model for production, I would pick Random Forest because it had the best F1, was fast to train, and gave interpretable feature importances (Sex, Fare, and Pclass were the most predictive features).

## 6. What I Learned

The biggest lesson was that **simple models can beat complex ones when the dataset is small**. I expected the neural network to win automatically because it is "deeper", but it did not. The second lesson was how much preprocessing matters — handling missing values and encoding categorical features properly had a bigger effect on final accuracy than the choice of model. Finally, I learned to always look at more than one metric: accuracy alone can hide problems when the classes are not perfectly balanced, so reporting precision, recall, F1-score, and the confusion matrix together gives a much clearer picture of how a model is really performing.
