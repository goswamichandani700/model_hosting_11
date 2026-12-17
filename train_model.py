import kagglehub
from kagglehub.exceptions import KaggleApiHTTPError
import pandas as pd
import joblib #used to save trained model
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, accuracy_score

# 1. Download and load the dataset
dataset_handle = "sergionefedov/will-this-order-come-back"
try:
    path = kagglehub.dataset_download(dataset_handle)
except KaggleApiHTTPError:
    # Unversioned lookup hits Kaggle's metadata API (403 without auth); fall back to cached version 1.
    path = kagglehub.dataset_download(f"{dataset_handle}/versions/1")
df = pd.read_csv(f"{path}/fashion_returns_master.csv")

# 2. Define feature groups
continuous_columns = [
    "price_usd", "discount_pct", "size_mismatch",
    "customer_prior_orders", "customer_prior_return_rate",
    "avg_review_rating", "num_reviews", "days_to_delivery"
]
nominal_columns = [
    "category", "fabric", "marketplace_region", "device", "fit_type"
]
binary_columns = [
    "ordered_multiple_sizes", "reviews_read", "size_chart_viewed",
    "model_shown", "return_shipping_free", "is_gift"
]

# 3. Select input and target columns
input_columns = continuous_columns + nominal_columns + binary_columns
X = df[input_columns].copy()
y = df["returned"]
X[binary_columns] = X[binary_columns].astype(int)

# 4. Prepare preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("ohe", OneHotEncoder(drop="first", sparse_output=False,
                         handle_unknown="ignore"), nominal_columns),
    ("scaler", StandardScaler(), continuous_columns),
    ("binary", "passthrough", binary_columns)
])

# 5. Split the dataset
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 6. Create and train the pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("all_scaler", StandardScaler()),
    ("nb", GaussianNB(var_smoothing=0.05))
])
model.fit(x_train, y_train)

# 7. Evaluate the model
y_pred_acc = model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred_acc)
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print(classification_report(y_test, y_pred_acc))

# 8. Save the complete trained pipeline
joblib.dump(model, "fashion_return_model.pkl")
print("Model saved successfully")

# 9. Save a sample testing record
x_test.iloc[0].to_json("sample_input.json", indent=4)
print("Sample input generated successfully")

# 10. Display valid categories
for column in nominal_columns:
    print(column, sorted(x_train[column].dropna().unique()))