# ============================
# 📌 Instagram Fake Account Detection Project
# ============================

# Libraries
import numpy as np
import pandas as pd 
import seaborn as sns
import matplotlib.pyplot as plt
from pandas.plotting import scatter_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    precision_recall_curve, roc_curve, auc
)
from sklearn import tree

# Consistent style
sns.set_theme(style="whitegrid", palette="muted")
plt.style.use("seaborn-v0_8")

# ============================
# Load Dataset
# ============================
df_train = pd.read_csv("train.csv")

print("=== Dataset Preview ===")
print(df_train.head())
print("\nShape:", df_train.shape)
print("\nInfo:")
print(df_train.info())
print("\nSummary Statistics:")
print(df_train.describe())
print("\nMissing Values:\n", df_train.isnull().sum())
print("\nTarget Distribution:\n", df_train['fake'].value_counts())
print("\nUnique Values per Column:\n", df_train.nunique())

# ============================
# Correlation Heatmap
# ============================
corr = df_train.corr(numeric_only=True)
plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Feature Correlation Matrix")
plt.show()

# ============================
# Data Distribution
# ============================
df_train.hist(figsize=(12,12))
plt.suptitle("Feature Distributions", fontsize=16)
plt.show()

# ============================
# Target Balance
# ============================
plt.figure(figsize=(6,4))
sns.countplot(x='fake', data=df_train, palette='coolwarm')
plt.title("Fake vs Genuine Accounts")
plt.xlabel("Account Type (0=Genuine, 1=Fake)")
plt.ylabel("Count")
plt.show()

# ============================
# Followers Analysis
# ============================
plt.figure(figsize=(20,10))
sns.countplot(x='#followers', hue='fake', data=df_train)
plt.title("Followers vs Fake/Genuine Accounts")
plt.show()

# Followers Binning
bins = [0, 25, 50, 100, 200, 300, 400, 500, 1000, 5000, 10000]
df_train['#followers_bins'] = pd.cut(df_train['#followers'], bins=bins)

followers_pivot = pd.crosstab(df_train['#followers_bins'], df_train['fake'])
followers_pivot.plot(kind='bar', stacked=True, figsize=(12,6), colormap='coolwarm')
plt.title("Followers Bins vs Fake Accounts")
plt.xlabel("Followers Range")
plt.ylabel("Number of Accounts")
plt.show()

# ============================
# Username Length vs Fake
# ============================
plt.figure(figsize=(12,6))
sns.countplot(x='nums/length username', hue='fake', data=df_train, palette="muted")
plt.title("Username Complexity vs Fake Accounts")
plt.show()

# ============================
# Private Accounts vs Fake
# ============================
plt.figure(figsize=(12,6))
sns.countplot(x='private', hue='fake', data=df_train, palette="Set2")
plt.title("Private Accounts vs Fake Accounts")
plt.show()

# ============================
# Pairplot (Better than scatter_matrix)
# ============================
sns.pairplot(df_train, hue='fake', diag_kind="kde", corner=True, palette="coolwarm")
plt.suptitle("Feature Relationships", y=1.02)
plt.show()

# ============================
# Boxplots
# ============================
df_train.plot(kind='box', subplots=True, layout=(4,4), figsize=(12,12), sharex=False, sharey=False)
plt.suptitle("Boxplots of Features", fontsize=16)
plt.show()

# ============================
# Train/Test Split
# ============================
X = df_train.drop(['#followers_bins', 'fake'], axis=1)
y = df_train['fake']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ============================
# Decision Tree Model
# ============================
model = DecisionTreeClassifier(max_depth=6, random_state=42)

print("\nTraining model...")
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# ============================
# Evaluation
# ============================
print("\n=== Model Evaluation ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Genuine','Fake'], yticklabels=['Genuine','Fake'])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Classification Report Heatmap (Validation)
report = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report).transpose().iloc[:-1, :3]

plt.figure(figsize=(6,4))
sns.heatmap(report_df, annot=True, cmap="YlGnBu", fmt=".2f")
plt.title("Classification Report Heatmap (Validation Set)")
plt.show()

# ============================
# Decision Tree Visualization
# ============================
plt.figure(figsize=(20,20))
tree.plot_tree(model, filled=True, feature_names=X.columns, class_names=['Genuine','Fake'], rounded=True)
plt.show()

# ============================
# Feature Importances
# ============================
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=True)

plt.figure(figsize=(10,6))
sns.barplot(x=importances, y=importances.index, palette="viridis", hue=importances.index, dodge=False, legend=False)
plt.title("Feature Importance in Fake Account Detection")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.show()

# ============================
# Test Dataset Evaluation
# ============================
df_test = pd.read_csv('test.csv')

# Apply same preprocessing
df_test['#followers_bins'] = pd.cut(df_test['#followers'], bins=bins)

X_test_final = df_test.drop(['#followers_bins', 'fake'], axis=1)
y_test_final = df_test['fake']

y_pred_final = model.predict(X_test_final)

print("\n=== Final Test Evaluation ===")
print("Test Accuracy:", accuracy_score(y_test_final, y_pred_final))
print("\nConfusion Matrix:\n", confusion_matrix(y_test_final, y_pred_final))
print("\nClassification Report:\n", classification_report(y_test_final, y_pred_final))

# Confusion Matrix Heatmap (Test Set)
cm_final = confusion_matrix(y_test_final, y_pred_final)
plt.figure(figsize=(6,4))
sns.heatmap(cm_final, annot=True, fmt='d', cmap='Oranges', xticklabels=['Genuine','Fake'], yticklabels=['Genuine','Fake'])
plt.title("Confusion Matrix (Test Set)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Classification Report Heatmap (Test Set)
report_final = classification_report(y_test_final, y_pred_final, output_dict=True)
report_final_df = pd.DataFrame(report_final).transpose().iloc[:-1, :3]

plt.figure(figsize=(6,4))
sns.heatmap(report_final_df, annot=True, cmap="YlOrBr", fmt=".2f")
plt.title("Classification Report Heatmap (Test Set)")
plt.show()

# Final Feature Importances
plt.figure(figsize=(10,6))
sns.barplot(x=model.feature_importances_, y=X_test_final.columns, palette="viridis", hue=X_test_final.columns, dodge=False, legend=False)
plt.title("Feature Importances on Test Data")
plt.show()

# ============================
# 🔥 Extra Visualizations
# ============================

# Pie Chart (Fake vs Genuine Accounts)
plt.figure(figsize=(6,6))
df_train['fake'].value_counts().plot.pie(
    autopct='%1.1f%%', 
    colors=["lightgreen","lightcoral"], 
    labels=["Genuine","Fake"]
)
plt.title("Fake vs Genuine Accounts Distribution")
plt.ylabel("")
plt.show()

# ROC Curve
y_prob = model.predict_proba(X_test_final)[:,1]
fpr, tpr, thresholds = roc_curve(y_test_final, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f"ROC Curve (AUC = {roc_auc:.2f})")
plt.plot([0,1],[0,1], color='navy', lw=2, linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Receiver Operating Characteristic (ROC Curve)")
plt.legend(loc="lower right")
plt.show()

# Precision-Recall Curve
precision, recall, thresholds = precision_recall_curve(y_test_final, y_prob)
plt.figure(figsize=(6,6))
plt.plot(recall, precision, color="purple", lw=2)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.show()

# Top 10 Features
top_features = importances.sort_values(ascending=False).head(10)
plt.figure(figsize=(8,6))
sns.barplot(x=top_features, y=top_features.index, palette="mako")
plt.title("Top 10 Important Features (Decision Tree)")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.show()

print("\nTop 10 Important Features:\n", top_features)

# ============================
# ✅ Project Summary
# ============================
print("\nProject Summary")
print(f"Train Accuracy: {accuracy_score(y_train, model.predict(X_train)):.2f}")
print(f"Test Accuracy : {accuracy_score(y_test, y_pred):.2f}")
print("Top Features influencing fake account detection:\n", importances.sort_values(ascending=False).head())
