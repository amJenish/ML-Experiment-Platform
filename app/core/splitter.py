import pandas as pd
from sklearn.model_selection import train_test_split
from app.core.data_store import get_csv_path
from app.routes.experiments import PreprocessPlan

class Split_Train_Test:

    def __init__(self, plan : PreprocessPlan, test_size: float= 0.2):
        path = get_csv_path(plan.data_id)
        self._df = pd.read_csv(path)
        self._X_train, self._X_test, self._y_train, self._y_test = train_test_split(self.df.drop(plan.target_col, axis=1), self._df[plan.target_col], test_size=test_size)
    
    def get_training_features(self):
        return self._X_train
    
    def get_training_targets(self):
        return self._y_train

    def get_testing_features(self):
        return self._X_test

    def get_testing_targets(self):
        return self._y_test
    
