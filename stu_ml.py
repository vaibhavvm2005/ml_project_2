import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import os

try:
    # pyrefly: ignore [missing-import]
    from category_encoders import TargetEncoder
except ImportError:
    TargetEncoder = None
    print("Warning: category_encoders not installed.")

def main():

    print("Loading Dataset")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, "student_performance.csv")

    if not os.path.exists(file_path):
        print(f"Error: Cannot find '{file_path}'")
        return

    # Read CSV
    try:
        df = pd.read_csv(file_path)
        if df.shape[1] == 1:
            raise Exception
    except:
        try:
            df = pd.read_csv(file_path, sep="\t", skiprows=1)
        except:
            print("Could not read the CSV correctly.")
            return

    print(f"Dataset Loaded Successfully.")
    print(f"Rows : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}\n")

    print(df.columns)

    # Remove extra spaces from column names
    df.columns = df.columns.str.strip()

    # Check required columns
    required = [
        "gender",
        "race/ethnicity",
        "parental level of education",
        "lunch",
        "test preparation course",
        "math score",
        "reading score",
        "writing score"
    ]

    for col in required:
        if col not in df.columns:
            print(f"Missing column: {col}")
            return

    # -------------------------
    # Missing Data
    # -------------------------

    print("\nHandling Missing Data")

    df.loc[0:25, "reading score"] = np.nan

    imputer = SimpleImputer(strategy="median")

    df["reading score"] = imputer.fit_transform(
        df[["reading score"]]
    ).ravel()

    print("Missing values after imputation:",
          df["reading score"].isnull().sum())

    # -------------------------
    # Log Transformation
    # -------------------------

    df["LogWriting"] = np.log1p(df["writing score"])

    print("Skewness:",
          round(df["LogWriting"].skew(), 2))

    # -------------------------
    # High Cardinality
    # -------------------------

    df["Team_ID"] = [
        "Team_" + str(np.random.randint(1, 150))
        for _ in range(len(df))
    ]

    if TargetEncoder is not None:

        encoder = TargetEncoder()

        df["Team_ID_Encoded"] = encoder.fit_transform(
            df["Team_ID"],
            df["math score"]
        )

    else:
        print("TargetEncoder not installed.")

    # -------------------------
    # One Hot Encoding
    # -------------------------

    df = pd.get_dummies(
        df,
        columns=[
            "gender",
            "race/ethnicity",
            "parental level of education",
            "lunch",
            "test preparation course"
        ],
        drop_first=True
    )

    # -------------------------
    # Feature Selection
    # -------------------------

    X = df.drop(columns=["math score", "Team_ID"], errors="ignore")

    y = df["math score"]

    selector = SelectKBest(
        score_func=mutual_info_regression,
        k=5
    )

    selector.fit(X, y)

    best_features = X.columns[
        selector.get_support()
    ].tolist()

    print("\nBest Features:")
    print(best_features)

    # -------------------------
    # Train/Test Split
    # -------------------------

    X = df[best_features]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print("\nTraining:", X_train.shape)
    print("Testing :", X_test.shape)

    # -------------------------
    # Linear Regression
    # -------------------------

    model = LinearRegression()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\nFirst Five Predictions\n")

    for i in range(5):
        print(
            f"Predicted: {predictions[i]:.2f}    Actual: {y_test.iloc[i]}"
        )

    print("\nComparison\n")

    actual = y_test.head(3).values

    predicted = predictions[:3]

    for i in range(3):

        p = round(predicted[i])

        a = actual[i]

        print(f"Model Guessed : {p}")
        print(f"Real Answer   : {a}")
        print(f"Difference    : {abs(a-p)}\n")


if __name__ == "__main__":
    main()