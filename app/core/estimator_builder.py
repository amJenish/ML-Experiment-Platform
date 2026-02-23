from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def build_estimator(params):

    if params.model_type == "logistic_regression":
        return build_logistic_regression()
    elif params.model_type == "svm":
        return build_svc
    elif params.model_type == "decision_tree":
        return build_decision_tree()
    else:
        raise ValueError("Unknown model")
    
def build_logistic_regression(params):
    return LogisticRegression(
            penalty=params.penalty,
            C=params.C,
            solver=params.solver,
            max_iter=params.max_iter,
            fit_intercept=params.fit_intercept,
        )

def build_svc(params):
    return SVC(
            kernel=params.kernel,
            C=params.C,
            gamma=params.gamma,
            degree=params.degree,
            probability=params.probability,
        )

def build_decision_tree(params):
    return DecisionTreeClassifier(
            criterion=params.criterion,
            max_depth=params.max_depth,
            min_samples_split=params.min_samples_split,
            min_samples_leaf=params.min_samples_leaf,
        )