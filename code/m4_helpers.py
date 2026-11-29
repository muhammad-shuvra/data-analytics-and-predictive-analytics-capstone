"""Helper functions for Milestone 4: the Milestone 3 steps, for more than one kind of model.

PURPOSE
    Milestone 3 fitted one kind of model (logistic regression). Research Questions 2 and 3
    compare several kinds of model under exactly the same rules. This file adds two small
    functions so the same notebook code can fit a logistic regression, a decision tree or a
    random forest. Preparing the predictors, predicting, scoring and
    choosing the cut-off are reused unchanged from m3_helpers.py, so the Milestone 3 results
    stay reproducible. The written plan, confirmed by the Milestone 3 feedback, compares
    logistic regression, a decision tree and a random forest.

SOURCES (so each call can be checked)
    Pipeline and OneHotEncoder:
        https://scikit-learn.org/stable/modules/compose.html
    LogisticRegression:
        https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
    DecisionTreeClassifier:
        https://scikit-learn.org/stable/modules/tree.html
    RandomForestClassifier:
        https://scikit-learn.org/stable/modules/ensemble.html#random-forests
"""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Reuse the Milestone 3 pieces instead of copying them, so there is one version of each.
from m3_helpers import make_X, TARGET, WEIGHT

SEED = 820   # one fixed number, so the tree and the forest give the same result on every run


# Settings for the tree and the forest, as chosen by Cell 2b: 5-fold cross-validation inside
# 2018, run 18 Nov 2026. Cell 2b also writes its winners here when it runs, so every later
# cell uses the chosen values.
SETTINGS = {
    "decision_tree": {"max_depth": 8, "min_samples_leaf": 100},
    "random_forest": {"n_estimators": 300, "min_samples_leaf": 50},
}


def make_classifier(name, settings=None):
    """Return a new, unfitted model of the kind asked for.

    name: "logistic", "decision_tree" or "random_forest".
    settings: a dictionary of settings to try (used by Cell 2b). If None, use SETTINGS above.
    Any choice of settings must use the development years only, never a test year.
    """
    if name == "logistic":
        # Same settings as Milestone 3, so this must reproduce the Milestone 3 tables exactly.
        return LogisticRegression(C=1.0, max_iter=1000)
    s = SETTINGS[name] if settings is None else settings
    if name == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=s["max_depth"],                # the most questions asked in a row
            min_samples_leaf=s["min_samples_leaf"],  # fewest households in a final group
            random_state=SEED)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=s["n_estimators"],          # number of trees
            min_samples_leaf=s["min_samples_leaf"],  # fewest households in a final group
            n_jobs=-1,              # use every processor core
            random_state=SEED)      # fixes the random choices so the run can be repeated
    raise ValueError(f"Unknown model name: {name}")   # clear message if the name is misspelled


def fit_any_model(df, use_weights, cols, name):
    """Fit one-hot encoding + the chosen model on df only, and return the fitted pipeline.

    This is fit_model() from Milestone 3 with one change: the model is chosen by `name`.
    use_weights: False = every household counts once;
                 True  = each household counts by FWEIGHT / mean(FWEIGHT).
    The encoder is inside the pipeline, so it learns its categories from df only
    (this is the leakage rule).
    """
    model = Pipeline([
        ("encode", OneHotEncoder(handle_unknown="ignore")),   # unseen category = all zeros
        ("clf", make_classifier(name)),                       # "clf" labels the model step
    ])
    w = df[WEIGHT] / df[WEIGHT].mean() if use_weights else None
    # "clf__sample_weight" (two underscores) hands the weights to the step called "clf".
    model.fit(make_X(df, cols), df[TARGET], clf__sample_weight=w)
    return model
