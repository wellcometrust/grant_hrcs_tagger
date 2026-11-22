import os

import click
import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import MultiLabelBinarizer
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit


def load_yaml_config(yaml_path: str):
    """Load yaml configuration file.

    Returns:
        dict: configuration dictionary
    """
    with open(yaml_path) as f:
        return yaml.safe_load(f)


def splitter(X, y, test_size):
    msss = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=5
    )

    train_idx, test_idx = next(msss.split(X, y))

    return train_idx, test_idx


def split_data_frame(df: pd.DataFrame, category: str, test_size=0.25):
    """Split data into training and test sets and return aligned metadata.

    Args:
        df (pd.DataFrame): Dataframe to split.
        test_size (float): Size of the test set.

    Returns:
        tuple: (train_df, test_df, train_meta_df, test_meta_df)

    Notes:
        - train_df/test_df keep original schema: label columns + final 'text' column.
          assumes 'text' is the last column and all prior columns are labels.
    """
    df = df.copy()
    df = df.dropna(subset=category)

    # Randomly shuffle dataframe and reset index; add a stable row id
    df = df.sample(frac=1, random_state=10).reset_index(drop=True)
    df["_row_id"] = df.index.astype(np.int64)
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(df[category])

    # Build X with two columns: text and row_id to keep perfect alignment
    X = np.column_stack((df["AllText"].to_numpy(), df["_row_id"].to_numpy()))

    train_idx, test_idx = splitter(X, y, test_size)

    transformed_df = pd.DataFrame(y, columns=mlb.classes_)
    transformed_df['text'] = pd.Series(X[:, 0], name='text')

    train_df = transformed_df.iloc[train_idx]
    test_val_df = transformed_df.iloc[test_idx]

    test_y = np.take(y, test_idx, axis=0)
    test_X = np.take(X, test_idx, axis=0)

    test_idx, val_idx = splitter(test_X, test_y, 0.4)

    test_df = test_val_df.iloc[test_idx]
    val_df = test_val_df.iloc[val_idx]

    return train_df, test_df, val_df


def save_train_test_data(train, test, val, output_dir):
    """Save training and test data to disk.

    Args:
        train (pd.DataFrame): Training data.
        test (pd.DataFrame): Test data.
        output_dir (str): Output directory.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    train.to_parquet(output_dir + "/train.parquet")
    test.to_parquet(output_dir + "/test.parquet")
    val.to_parquet(output_dir + "/val.parquet")


@click.command()
@click.argument("config")
@click.argument("clean_data")
@click.argument("output_dir")
def processing_pipeline(config, clean_data, output_dir):
    """Process data into train, test datasets.

    Args:
        config(str): Path to config file.
        clean_data(str): Location of clean data parquet.
        output_dir(str): Base output directory path.

    """
    config = load_yaml_config(config)
    for category in ["RA", "RA_top", "HC"]:
        data = pd.read_parquet(clean_data)

        if not config["preprocess_settings"]["cased"]:
            data["AllText"] = data["AllText"].str.lower()

        train, test, val = split_data_frame(
            data, category, config["preprocess_settings"]["test_train_split"]
        )

        output_sub_dir = f"{output_dir}/{category.lower()}"
        save_train_test_data(train, test, val, output_sub_dir)


if __name__ == "__main__":
    processing_pipeline()
