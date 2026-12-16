import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

# 1. Doc du lieu
df = pd.read_csv("data/iris.csv")
X = df.iloc[:, :4].to_numpy()
y = df["nhan"].to_numpy()

# 2. Chia du lieu train va test
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# 3. Chuan hoa du lieu
sc = StandardScaler().fit(X_tr)

# 4. Tao mang noron MLP
mlp = MLPClassifier(
    hidden_layer_sizes=(16, 8),
    max_iter=2000,
    random_state=0
)

# 5. Huan luyen mo hinh
mlp.fit(sc.transform(X_tr), y_tr)

# 6. Danh gia do chinh xac
accuracy = mlp.score(sc.transform(X_te), y_te)

print("MLP Accuracy:", round(accuracy, 3))