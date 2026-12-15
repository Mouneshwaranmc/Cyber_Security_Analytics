import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, SVR
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

#load dataset
df = pd.read_csv("cyber_security.csv")
print(df)

#data understanding
print(df.head())
print(df.tail())
print(df.shape)
print(df.columns)
df.info()
print(df.describe())
print(df["label"].value_counts())

#data cleaning
print(df.isnull().sum())
print(df.duplicated().sum())

#category to numerical
df["label"] = df["label"].map({
    "Normal": 0,
    "Attack": 1
})

#one-hot encoding
df = pd.get_dummies(df, columns=["proto"], dtype=int)
print(df.head())

#visualization
#count plot - attack vs normal
sns.countplot(x="label", data=df)
plt.title("Attack vs Normal Distribution")
plt.xlabel("Network Status (0-Normal, 1-Attack)")
plt.ylabel("Count")
plt.show()

#scatter plot - source packets vs destination packets
sns.scatterplot(x="spkts", y="dpkts", hue="label", data=df)
plt.title("Network Traffic Classification")
plt.xlabel("Source Packets")
plt.ylabel("Destination Packets")
plt.show()

#classification input and output
x_cls = df[["dur", "spkts", "dpkts", "sttl", "dttl",
            "sbytes", "dbytes", "proto_icmp",
            "proto_tcp", "proto_udp"]]

y_cls = df["label"]

#regression input and output
x_reg = df[["dur", "spkts", "dpkts", "sttl", "dttl",
            "proto_icmp", "proto_tcp", "proto_udp"]]

y_reg = df["Traffic_Volume"]

#classification train test split
x_cls_train, x_cls_test, y_cls_train, y_cls_test = train_test_split(
    x_cls, y_cls, test_size=0.25, random_state=42, stratify=y_cls
)

#regression train test split
x_reg_train, x_reg_test, y_reg_train, y_reg_test = train_test_split(
    x_reg, y_reg, test_size=0.25, random_state=42
)

#SVC model creation using pipeline
svc_linear = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC(kernel="linear", C=1))
])

svc_poly = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC(kernel="poly", C=1, degree=3, gamma=0.1))
])

svc_rbf = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC(kernel="rbf", C=1, gamma=0.1))
])

#SVC model training
svc_linear.fit(x_cls_train, y_cls_train)
svc_poly.fit(x_cls_train, y_cls_train)
svc_rbf.fit(x_cls_train, y_cls_train)

#SVR model creation using pipeline
svr_linear = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVR(kernel="linear", C=1, epsilon=0.1))
])

svr_poly = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVR(kernel="poly", C=1, degree=3,
                  gamma=0.1, epsilon=0.1))
])

svr_rbf = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVR(kernel="rbf", C=1,
                  gamma=0.1, epsilon=0.1))
])

#SVR model training
svr_linear.fit(x_reg_train, y_reg_train)
svr_poly.fit(x_reg_train, y_reg_train)
svr_rbf.fit(x_reg_train, y_reg_train)

#SVC prediction
y_pred_linear = svc_linear.predict(x_cls_test)
y_pred_poly = svc_poly.predict(x_cls_test)
y_pred_rbf = svc_rbf.predict(x_cls_test)

#SVR prediction
y_reg_linear = svr_linear.predict(x_reg_test)
y_reg_poly = svr_poly.predict(x_reg_test)
y_reg_rbf = svr_rbf.predict(x_reg_test)

#linear SVC evaluation
print("\nLinear SVC")
print("Accuracy:", accuracy_score(y_cls_test, y_pred_linear))
print("Confusion Matrix:\n", confusion_matrix(y_cls_test, y_pred_linear))
print(classification_report(y_cls_test, y_pred_linear))

#polynomial SVC evaluation
print("\nPolynomial SVC")
print("Accuracy:", accuracy_score(y_cls_test, y_pred_poly))
print("Confusion Matrix:\n", confusion_matrix(y_cls_test, y_pred_poly))
print(classification_report(y_cls_test, y_pred_poly))

#RBF SVC evaluation
print("\nRBF SVC")
print("Accuracy:", accuracy_score(y_cls_test, y_pred_rbf))
print("Confusion Matrix:\n", confusion_matrix(y_cls_test, y_pred_rbf))
print(classification_report(y_cls_test, y_pred_rbf))

#linear SVR evaluation
print("\nLinear SVR")
print("MAE:", mean_absolute_error(y_reg_test, y_reg_linear))
print("MSE:", mean_squared_error(y_reg_test, y_reg_linear))
print("RMSE:", np.sqrt(mean_squared_error(y_reg_test, y_reg_linear)))
print("R2 Score:", r2_score(y_reg_test, y_reg_linear))

#polynomial SVR evaluation
print("\nPolynomial SVR")
print("MAE:", mean_absolute_error(y_reg_test, y_reg_poly))
print("MSE:", mean_squared_error(y_reg_test, y_reg_poly))
print("RMSE:", np.sqrt(mean_squared_error(y_reg_test, y_reg_poly)))
print("R2 Score:", r2_score(y_reg_test, y_reg_poly))

#RBF SVR evaluation
print("\nRBF SVR")
print("MAE:", mean_absolute_error(y_reg_test, y_reg_rbf))
print("MSE:", mean_squared_error(y_reg_test, y_reg_rbf))
print("RMSE:", np.sqrt(mean_squared_error(y_reg_test, y_reg_rbf)))
print("R2 Score:", r2_score(y_reg_test, y_reg_rbf))

#network attack detection - decision boundary
x_visual = x_cls_train[["spkts", "dpkts"]]
models = [svc_linear, svc_poly, svc_rbf]
kernels = ["Linear", "Polynomial", "RBF"]

plt.figure(figsize=(10, 8))
for i, model in enumerate(models):

    svc = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(**model.named_steps["model"].get_params()))
    ])
    svc.fit(x_visual, y_cls_train)
    ax = plt.subplot(2, 2, i + 1)
    DecisionBoundaryDisplay.from_estimator(
        svc, x_visual,
        response_method="decision_function",
        plot_method="contour",
        levels=[-1, 0, 1],
        colors=["blue", "black", "red"],
        linestyles=["--", "-", "--"],
        ax=ax
    )

    plt.scatter(x_visual["spkts"], x_visual["dpkts"],
                c=y_cls_train, cmap="coolwarm", s=20)
    plt.title(f"{kernels[i]} - Network Attack Detection")
    plt.xlabel("Source Packets")
    plt.ylabel("Destination Packets")
plt.tight_layout()
plt.show()

#actual vs predicted traffic volume
plt.figure(figsize=(10, 8))

#linear
plt.subplot(2, 2, 1)
plt.scatter(y_reg_test, y_reg_linear, color="blue")
plt.plot([y_reg_test.min(), y_reg_test.max()],
         [y_reg_test.min(), y_reg_test.max()], color="red")
plt.title("Linear - Traffic Volume Prediction")
plt.xlabel("Actual Traffic Volume")
plt.ylabel("Predicted Traffic Volume")

#polynomial
plt.subplot(2, 2, 2)
plt.scatter(y_reg_test, y_reg_poly, color="green")
plt.plot([y_reg_test.min(), y_reg_test.max()],
         [y_reg_test.min(), y_reg_test.max()], color="red")
plt.title("Polynomial - Traffic Volume Prediction")
plt.xlabel("Actual Traffic Volume")
plt.ylabel("Predicted Traffic Volume")

#rbf
plt.subplot(2, 2, 3)
plt.scatter(y_reg_test, y_reg_rbf, color="orange")
plt.plot([y_reg_test.min(), y_reg_test.max()],
         [y_reg_test.min(), y_reg_test.max()], color="red")
plt.title("RBF - Traffic Volume Prediction")
plt.xlabel("Actual Traffic Volume")
plt.ylabel("Predicted Traffic Volume")
plt.tight_layout()
plt.show()