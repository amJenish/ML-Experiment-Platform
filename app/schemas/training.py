from pydantic import BaseModel, Field
from typing import Annotated, Literal, Optional, Union

# Classification params


class LogisticRegressionParams(BaseModel):
    model_type: Literal["logistic_regression"]
    penalty: Literal["l1", "l2", "elasticnet", "none"] = "l2"
    C: float = 1.0
    solver: Literal["lbfgs", "liblinear", "newton-cg", "sag", "saga"] = "lbfgs"
    max_iter: int = 100
    fit_intercept: bool = True

class SVMParams(BaseModel):
    model_type: Literal["svm"]
    kernel: Literal["linear", "rbf", "poly", "sigmoid"] = "rbf"
    C: float = 1.0
    gamma: Literal["scale", "auto"] = "scale"
    degree: int = 3
    probability: bool = False

class DecisionTreeParams(BaseModel):
    model_type: Literal["decision_tree"]
    criterion: Literal["gini", "entropy", "log_loss"] = "gini"
    max_depth: Optional[int] = None
    min_samples_split: int = 2
    min_samples_leaf: int = 1

class RandomForestParams(BaseModel):
    model_type: Literal["random_forest"]
    n_estimators: int = 100
    criterion: Literal["gini", "entropy", "log_loss"] = "gini"
    max_depth: Optional[int] = None
    min_samples_split: int = 2
    min_samples_leaf: int = 1

class GradientBoostParams(BaseModel):
    model_type: Literal["gradient_boost"]
    n_estimators: int = 100
    learning_rate: float = 0.1
    max_depth: int = 3



ClassificationModel = Annotated[
    Union[
        LogisticRegressionParams,
        SVMParams,
        DecisionTreeParams,
        RandomForestParams,
        GradientBoostParams,
    ],
    Field(discriminator="model_type"),
]

class ClassificationRun(BaseModel):
    task_type: Literal["classification"]
    model: ClassificationModel


TrainingPlan= Annotated[
    Union[ClassificationRun],
    Field(discriminator="task_type"),
]