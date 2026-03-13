#%%
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
#%%
class IrisSVM:
    def __init__(self, C_value):
        self.C_value = C_value
        self.model = SVC(C=self.C_value, kernel="rbf", gamma="scale", random_state=0)

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def test(self, X_test, y_test):
        preds = self.model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        return acc, preds
#%%
def print_result(param_name, param_value, acc):
    print(f"Tested {param_name}={param_value} | Accuracy: {round(acc, 2)}")
#%%
def load_X_y(csv_path):
    df = pd.read_csv(csv_path)
    drop_cols = [c for c in ["target", "flower_name"] if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df["target"]
    return X, y
#%%
def main():

    X, y = load_X_y("iris_clean.csv")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

    c_values = [0.1, 0.5, 1.0, 2.0, 5.0]
    best_acc = -1.0
    best_c = None

    for c in c_values:
        clf = IrisSVM(C_value=c)
        clf.train(X_train, y_train)
        acc, _ = clf.test(X_test, y_test)
        print_result("C", c, acc)

        if acc > best_acc:
            best_acc = acc
            best_c = c

    printed = 0
    while printed < 1:
        print("Best C:", best_c)
        print("Best Accuracy:", round(best_acc, 4))
        printed += 1

if __name__ == "__main__":
    main()