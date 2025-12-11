import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from collections import Counter

# Load CSV dataset
spam_dataframe = pd.read_csv("spam.csv")

# Convert ham/spam → 0/1
spam_target = spam_dataframe["Class"].map({"ham": 0, "spam": 1}).values
spam_data = spam_dataframe.drop(columns=["Class"]).values


# Per-class accuracy helper
def per_class_accuracy(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    return cm.diagonal() / cm.sum(axis=1)


# Majority vote fusion
def fused_predict(models, test_data_scaled):
    preds = np.column_stack([m.predict(test_data_scaled) for m in models])
    fused = []
    for row in preds:
        fused.append(Counter(row).most_common(1)[0][0])
    return np.array(fused)


# Train and evaluate all models
def train_and_eval(training_data, training_target, test_data, test_target):
    scaler = StandardScaler()
    training_data_scaled = scaler.fit_transform(training_data)
    test_data_scaled = scaler.transform(test_data)

    # Base learners for fusion
    dt = DecisionTreeClassifier(random_state=0)
    nb = GaussianNB()
    lr = LogisticRegression(max_iter=2000)

    dt.fit(training_data_scaled, training_target)
    nb.fit(training_data_scaled, training_target)
    lr.fit(training_data_scaled, training_target)

    fusion_preds = fused_predict([dt, nb, lr], test_data_scaled)

    # Adaboost (200 estimators)
    ada = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(),
        n_estimators=200,
        random_state=0
    )
    ada.fit(training_data_scaled, training_target)
    ada_preds = ada.predict(test_data_scaled)

    # Random Forest (1000 trees)
    rf = RandomForestClassifier(
        n_estimators=1000,
        random_state=0,
        n_jobs=-1
    )
    rf.fit(training_data_scaled, training_target)
    rf_preds = rf.predict(test_data_scaled)

    return {
        "fusion": (accuracy_score(test_target, fusion_preds),
                   per_class_accuracy(test_target, fusion_preds),
                   confusion_matrix(test_target, fusion_preds)),

        "ada": (accuracy_score(test_target, ada_preds),
                per_class_accuracy(test_target, ada_preds),
                confusion_matrix(test_target, ada_preds)),

        "rf": (accuracy_score(test_target, rf_preds),
               per_class_accuracy(test_target, rf_preds),
               confusion_matrix(test_target, rf_preds))
    }


# First 1000 train, remaining test
spam_training_data_fixed = spam_data[:1000]
spam_training_target_fixed = spam_target[:1000]

spam_test_data_fixed = spam_data[1000:]
spam_test_target_fixed = spam_target[1000:]

results_fixed = train_and_eval(
    spam_training_data_fixed,
    spam_training_target_fixed,
    spam_test_data_fixed,
    spam_test_target_fixed
)

print(" Split (First 1000 train, 3601 test)")

for model, (acc, per_class, cm) in results_fixed.items():
    print(f"\nMODEL: {model.upper()}")
    print("Accuracy:", acc)
    print("Per-class accuracy:", per_class)
    print("Confusion matrix:\n", cm)


# training size experiments
splits = [0.5, 0.6, 0.7, 0.8]
results_splits = []

print(" training size expirements (Fusion vs AdaBoost vs RF)")


for split in splits:
    n_train = int(len(spam_data) * split)

    spam_training_set_data = spam_data[:n_train]
    spam_training_set_target = spam_target[:n_train]

    spam_test_set_data = spam_data[n_train:]
    spam_test_set_target = spam_target[n_train:]

    out = train_and_eval(
        spam_training_set_data,
        spam_training_set_target,
        spam_test_set_data,
        spam_test_set_target
    )

    results_splits.append([
        split,
        out["fusion"][0],
        out["ada"][0],
        out["rf"][0]
    ])

    print(f"\n Split {int(split*100)}%-{100-int(split*100)}%")
    print("Fusion accuracy:", out["fusion"][0])
    print("AdaBoost accuracy:", out["ada"][0])
    print("RF accuracy:", out["rf"][0])


# Save split results to CSV for plotting
df_out = pd.DataFrame(
    results_splits,
    columns=["TrainSplit", "FusionAcc", "AdaAcc", "RFAcc"]
)

df_out.to_csv("training_size_results.csv", index=False)

print("\nSaved: training_size_results.csv")

