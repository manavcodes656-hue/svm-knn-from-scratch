import numpy as np 
def train_test_split(x,y,test_size=0.2 , random_state=42):
    rng = np.random.default_rng(random_state)

    indices = rng.permutation(len(x))
    test_count = int(len(x)*test_size)
    test_indices = indices[:test_count]
    train_indices = indices[test_count:]
    return (x[train_indices], x[test_indices], y[train_indices], y[test_indices])

def standardize(X_train,X_test):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)

    std[std == 0] = 1

    X_train_scaled = (X_train - mean) / std
    X_test_scaled = (X_test - mean) / std
    return X_train_scaled, X_test_scaled
