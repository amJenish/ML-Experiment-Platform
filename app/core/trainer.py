from app.core.estimator_builder import build_estimator

class Trainer:

    def __init__(self, X_train, y_train):
        self._X_train = X_train
        self._y_train = y_train

    def get_X_train(self):
        return self._X_train
    
    def get_y_train(self):
        return self._y_train
    
        
class ClassificationTrainer:
    def __init__(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train
        self.model = None

    def fit(self, params):
        self.model = build_estimator("classification", params)
        self.model.fit(self.X_train, self.y_train)
        return self

    def predict(self, X_test):
        if self.model is None:
            raise RuntimeError("Model not fit yet")
        return self.model.predict(X_test)
    

