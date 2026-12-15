# for data manipulation
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
# for model training, tuning, and evaluation
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report
# for model serialization
import joblib
import mlflow

# Configure local MLflow experiment tracking
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("tourism-package-experiment")

# Load pre-split features and target datasets from the preparation stage
Xtrain = pd.read_csv("Xtrain.csv")
Xtest  = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze()
ytest  = pd.read_csv("ytest.csv").squeeze()

# List of numerical features in the dataset
numeric_features = [
    "Age",                         # Age of the customer
    "CityTier",                    # City category based on development tier
    "NumberOfPersonVisiting",      # Total number of people accompanying customer
    "PreferredPropertyStar",       # Preferred hotel star rating
    "NumberOfTrips",               # Average number of trips taken annually
    "Passport",                    # Whether customer holds a valid passport (0 or 1)
    "OwnCar",                      # Whether customer owns a car (0 or 1)
    "NumberOfChildrenVisiting",    # Number of children under 5 visiting
    "MonthlyIncome",               # Gross monthly income of the customer
    "PitchSatisfactionScore",      # Customer's satisfaction score with the sales pitch
    "NumberOfFollowups",           # Total number of post-pitch salesperson follow-ups
    "DurationOfPitch",             # Duration of the sales pitch in minutes
]

# List of categorical features in the dataset
categorical_features = [
    "TypeofContact",               # Method of contact (Self Inquiry or Company Invited)
    "Occupation",                  # Customer's occupation status
    "Gender",                      # Standardized gender of the customer
    "MaritalStatus",               # Marital status of the customer
    "Designation",                 # Customer's current job designation
    "ProductPitched",              # The product type pitched to the customer
]

# Calculate positive class weights to compensate for target class imbalance
class_weight = ytrain.value_counts()[0] / ytrain.value_counts()[1]
print(f"Imbalance scaling factor: {class_weight:.4f}")

# Construct standard transformers for numerical and categorical domains
preprocessor = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric_features),
    (make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), categorical_features)
)

# Initialize base XGBoost classifier with calculated pos scale weights
xgb_model = XGBClassifier(
    scale_pos_weight=class_weight, 
    random_state=42, 
    eval_metric="logloss",
    use_label_encoder=False
)

# Define hyperparameter grid for fast execution under automated runners
param_grid = {
    "xgbclassifier__n_estimators": [50, 100],
    "xgbclassifier__max_depth": [3, 5],
    "xgbclassifier__learning_rate": [0.05, 0.1],
}

# Combine data preprocessing pipeline and classifier model
model_pipeline = make_pipeline(preprocessor, xgb_model)

# Set up Grid Search parameter tuning with F1 scoring
grid_search = GridSearchCV(
    estimator=model_pipeline,
    param_grid=param_grid,
    cv=3,
    scoring="f1",
    n_jobs=-1,
    verbose=1
)

# Start tracking the search process within a parent MLflow run
with mlflow.start_run():
    print("Starting hyperparameter tuning...")
    grid_search.fit(Xtrain, ytrain)

    # Log all parameter combinations and their mean test scores as nested sub-runs
    results = grid_search.cv_results_
    for i in range(len(results["params"])):
        param_set = results["params"][i]
        mean_score = results["mean_test_score"][i]
        std_score = results["std_test_score"][i]

        # Track nested sub-run parameter metrics
        with mlflow.start_run(nested=True):
            mlflow.log_params(param_set)
            mlflow.log_metric("mean_test_score", mean_score)
            mlflow.log_metric("std_test_score", std_score)

    # Track the optimal hyperparameters on the global model run
    mlflow.log_params(grid_search.best_params_)

    # Extract and evaluate the best performing estimator model pipeline
    best_model = grid_search.best_estimator_
    print("Best parameters selected:", grid_search.best_params_)

    # Define custom classification decision boundary threshold matching reference style
    classification_threshold = 0.45

    # Predict probabilities and apply custom classification threshold to splits
    y_pred_train_proba = best_model.predict_proba(Xtrain)[:, 1]
    y_pred_train = (y_pred_train_proba >= classification_threshold).astype(int)

    y_pred_test_proba = best_model.predict_proba(Xtest)[:, 1]
    y_pred_test = (y_pred_test_proba >= classification_threshold).astype(int)

    # Extract comprehensive metrics across classification splits
    train_report = classification_report(ytrain, y_pred_train, output_dict=True)
    test_report = classification_report(ytest, y_pred_test, output_dict=True)
    print("
--- Test Split Classification Report ---")
    print(classification_report(ytest, y_pred_test))

    # Log performance parameters dynamically to the active run
    mlflow.log_metrics({
        "train_accuracy": train_report["accuracy"],
        "train_precision": train_report["1"]["precision"],
        "train_recall": train_report["1"]["recall"],
        "train_f1-score": train_report["1"]["f1-score"],
        "test_accuracy": test_report["accuracy"],
        "test_precision": test_report["1"]["precision"],
        "test_recall": test_report["1"]["recall"],
        "test_f1-score": test_report["1"]["f1-score"]
    })

    # Save serialized model inside deployment directory and log artifact in MLflow run
    model_path = "tourism_project/deployment/best_model.joblib"
    joblib.dump(best_model, model_path)
    mlflow.log_artifact(model_path, artifact_path="model")
    print(f"Model serialized and saved successfully to {model_path}")
