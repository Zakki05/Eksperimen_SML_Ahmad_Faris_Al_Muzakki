import pandas as pd
from sklearn.datasets import load_breast_cancer


def main():
    data = load_breast_cancer(as_frame=True)

    df = data.frame

    df.to_csv("breast_cancer_raw/breast_cancer.csv", index=False)

    print("Dataset berhasil dibuat.")
    print("Lokasi: breast_cancer_raw/breast_cancer.csv")
    print("Shape:", df.shape)
    print(df.head())


if __name__ == "__main__":
    main()
