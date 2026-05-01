from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

X = [[0,0],[0,1],[1,0],[1,1]]
y = [0,1,1,0]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

model = MLPClassifier(hidden_layer_sizes=(5,), max_iter=1000)
model.fit(X_train, y_train)

print("Accuracy:", model.score(X_test, y_test))