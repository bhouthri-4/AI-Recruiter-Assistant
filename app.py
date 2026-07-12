from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        file = request.files.get("dataset")
        if file is None or file.filename == "":
            error = "No file uploaded. Please select a CSV file."
            return render_template("index.html", result=result, error=error)

        try:
            df = pd.read_csv(file)
        except Exception as e:
            error = f"Failed to read CSV file: {e}"
            return render_template("index.html", result=result, error=error)

        target = request.form.get("target")
        if not target or target not in df.columns:
            error = "Target column not provided or not found in dataset."
            return render_template("index.html", result=result, error=error)

        X = df.drop(columns=[target])
        y = df[target]

        # Encode categorical columns safely
        for col in X.select_dtypes(include=["object", "category"]).columns:
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))

        if y.dtype == "object" or str(y.dtype).startswith("category"):
            y = LabelEncoder().fit_transform(y.astype(str))

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = RandomForestClassifier()
        model.fit(X_train, y_train)

        result = round(model.score(X_test, y_test) * 100, 2)

    return render_template("index.html", result=result, error=error)


if __name__ == "__main__":
    app.run(debug=True)
