import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(input_path):
    df = pd.read_csv(input_path)
    return df


def clean_data(df):
    df = df.copy()
    df = df.drop_duplicates()
    return df


def split_feature_target(df, target_column="target"):
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y


def scale_features(X):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_processed = pd.DataFrame(
        X_scaled,
        columns=X.columns
    )

    return X_processed


def save_preprocessed_data(processed_df, output_dir, target_column="target"):
    train_df, test_df = train_test_split(
        processed_df,
        test_size=0.2,
        random_state=42,
        stratify=processed_df[target_column]
    )

    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(output_dir, "train.csv")
    test_path = os.path.join(output_dir, "test.csv")
    processed_path = os.path.join(output_dir, "processed_data.csv")

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    processed_df.to_csv(processed_path, index=False)

    print("Preprocessing otomatis selesai.")
    print(f"Train data      : {train_df.shape}")
    print(f"Test data       : {test_df.shape}")
    print(f"Processed data  : {processed_df.shape}")
    print(f"Output folder   : {output_dir}")


def preprocess_data(input_path, output_dir, target_column="target"):
    df = load_data(input_path)

    df = clean_data(df)

    X, y = split_feature_target(df, target_column)

    X_processed = scale_features(X)

    processed_df = X_processed.copy()
    processed_df[target_column] = y.values

    save_preprocessed_data(
        processed_df=processed_df,
        output_dir=output_dir,
        target_column=target_column
    )


if __name__ == "__main__":
    preprocess_data(
        input_path="../breast_cancer_raw/breast_cancer.csv",
        output_dir="breast_cancer_preprocessing",
        target_column="target"
    )
