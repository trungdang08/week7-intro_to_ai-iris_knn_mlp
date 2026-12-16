import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

# 1. Doc du lieu
df = pd.read_csv("data/iris.csv")

X = df.iloc[:, :4].to_numpy()
y = df["nhan"].to_numpy()

# 2. Chia du lieu
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# 3. Mo hinh k-NN
def knn_predict(x, k=5):
    d = np.sqrt(((X_tr - x) ** 2).sum(axis=1))
    idx = np.argsort(d)[:k]
    return np.bincount(y_tr[idx]).argmax()

pred_knn = np.array([knn_predict(x) for x in X_te])
acc_knn = (pred_knn == y_te).mean()

# 4. Mo hinh MLP
sc = StandardScaler().fit(X_tr)

mlp = MLPClassifier(
    hidden_layer_sizes=(16, 8),
    max_iter=2000,
    random_state=0
)

mlp.fit(sc.transform(X_tr), y_tr)

pred_mlp = mlp.predict(sc.transform(X_te))
acc_mlp = (pred_mlp == y_te).mean()

# 5. In ket qua
print("So mau huan luyen:", len(X_tr))
print("So mau kiem tra:", len(X_te))

print("k-NN Accuracy:", round(acc_knn, 3))
print("MLP Accuracy:", round(acc_mlp, 3))

print("k-NN so mau dung:", np.sum(pred_knn == y_te))
print("MLP so mau dung:", np.sum(pred_mlp == y_te))

# 6. Ve bieu do
models = ["k-NN (k=5)", "MLP (16,8)"]
scores = [acc_knn * 100, acc_mlp * 100]

plt.figure(figsize=(8, 5))

plt.bar(models, scores, color=["steelblue", "orange"])

plt.title("So sanh k-NN va MLP tren Iris")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 105)

for i in range(len(scores)):
    plt.text(
        i, scores[i] + 1,
        f"{scores[i]:.2f}%",
        ha="center"
    )

plt.tight_layout()
plt.savefig("comparison.png", dpi=300)
plt.show()