import pandas as pd


def load_csv(uploaded_file):

    encodings = ["utf-8", "latin1", "cp1252"]

    for encoding in encodings:
        try:
            uploaded_file.seek(0)

            df = pd.read_csv(
                uploaded_file,
                encoding=encoding,
                sep=None,
                engine="python"
            )

            if df.empty:
                raise ValueError("The CSV file is empty.")

            df.columns = [
                str(col).strip() for col in df.columns
            ]

            return df

        except UnicodeDecodeError:
            continue

    raise ValueError("Unable to read CSV encoding.")


def get_dataset_info(df):

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
        "data_types": {
            col: str(dtype)
            for col, dtype in df.dtypes.items()
        },
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum())
    }