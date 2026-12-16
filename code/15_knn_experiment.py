import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/iris.csv")
X, y = df.iloc[:, :4].to_numpy(), df["nhan"].to_numpy()
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)

def knn_predict(x, k=5):
    d = np.sqrt(((X_tr - x) ** 2).sum(axis=1))   # khoảng cách Euclid
    idx = np.argsort(d)[:k]                      # k láng giềng gần nhất
    return np.bincount(y_tr[idx]).argmax()       # bỏ phiếu đa số

for k in [1, 3, 5, 7, 9]:
    pred = np.array([knn_predict(x, k) for x in X_te])
    accuracy = (pred == y_te).mean()

    print("k =", k, "| Accuracy =", round(accuracy, 3))
