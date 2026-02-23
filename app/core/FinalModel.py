from app.schemas.preprocess import PreprocessPlan, ColumnPlan
from app.core.data_store import get_csv_path
from app.core.splitter import Split_Train_Test
from app.core.preprocessor import Preprocessor
from app.schemas.training import TrainingPlan
from app.core.estimator_builder import build_estimator
from app.core.trainer import Trainer
from app.schemas.training import LogisticRegressionParams, DecisionTreeParams, SVMParams, RandomForestParams, GradientBoostParams
from app.core.trainer import ClassificationTrainer

import pandas as pd

class RunProcess:

    def __init__(self, plan: PreprocessPlan):
        path = get_csv_path(plan.dataset_id)
        self.df = pd.read_csv(path)
        self._plan = plan
        self._preprocessor = Preprocessor(plan=plan)
        self._trainer = None
    
    def split_data(self, test_size=0.2):
        splitter = Split_Train_Test(self._plan, test_size=test_size)

        return splitter.get_training_features(), splitter.get_testing_features(), splitter.get_training_targets(), splitter.get_testing_targets()
    
    def preprocessor_fit(self, df: pd.DataFrame):
        self._preprocessor = self._preprocessor.fit(df)
    
    def preprocessor_transform(self, df: pd.DataFrame):
        return self._preprocessor.transform(df)
    
    def get_feature_names(self):
        return self._preprocessor.feature_names()
    
    def models_get_results(self, X_train, y_train, X_test, plan: TrainingPlan):
        if plan.task_type != "classification":
            raise ValueError("Only classification supported as of right now")

        self._trainer = ClassificationTrainer(X_train, y_train)
        self._trainer.fit(plan.model)
        return self._trainer.predict(X_test)
            
        