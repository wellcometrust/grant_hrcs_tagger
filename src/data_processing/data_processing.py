import akin
import json
import numpy as np
import pandas as pd
import string
from pathlib import Path
from nihr_data import read_nihr_dataset
from ukhra_data import load_combined_ukhra_datasets

current_dir = Path(__file__).parent

with open(current_dir / 'transforms' / 'references.json', 'rt') as ref_file:
    text_abstract_refs = json.load(ref_file)

with open(current_dir / 'transforms' / 'hc_mapping.json', 'rt') as hc_map_file:
    hc_map = json.load(hc_map_file)


def hc_rename(hc_values):
    """Standardise HC naming across the dataset.

    Args:
        hc_value(str): health category name.

    Returns:
        list: Standardised health category names.

    """
    hc_values = hc_values.apply(lambda lst: [x.strip().lower() for x in lst])
    hc_values = hc_values.apply(lambda lst: [hc_map.get(x, x) for x in lst])

    return hc_values


def deduplicate(df):
    """Remove duplicate and near duplicate texts from AllText column.

    Args:
        df(pd.DataFrame): Dataframe containing text corpus to deduplicate.

    Returns:
        pd.DataFrame: Dataframe with duplicates removed.

    """
    df["lower"] = df["AllText"].str.lower()
    df.drop_duplicates(subset="lower", inplace=True, keep="last")

    # Remove near duplicate texts using locality sensitive hashing.
    minhash = akin.OPMinHash(n_gram=9, permutations=100, hash_bits=64, seed=3)
    signatures = minhash.transform(df["lower"])

    lsh = akin.LSH(
        minhash.permutations,
        jaccard_similarity=0.6,
        probability=0.95,
        seed=1
    )

    lsh.update(signatures, df.index)

    keep = set()
    drop = set()
    for i in df.index:
        if i in drop:
            continue

        keep.add(i)
        matches = lsh.query(i, include_similarity=True)

        for match in matches:
            if match[0] >= 0.6:
                drop.add(match[1])

    df = df.filter(list(keep), axis=0)
    df.drop(columns=["lower"], inplace=True)

    return df


def clean_text_column(df, col, text_type):
    """Clean and combine title and abstract texts.

    Args:
        df(pd.DataFrame): Dataset containing AwardTitle and AwardAbstract str columns.

    Returns:
        pd.DataFrame: Returns dataframe with cleaned and combined AllText str column.

    """
    ref = text_abstract_refs[text_type]
    df = df.loc[~df[col].str.strip().str.lower().isin(ref["drop"])]
    df[col] = df[col].fillna("")

    df[col] = np.where(
        df[col].str.strip().str.lower().isin(ref["nulls"]), "", df[col]
    )

    for prefix in ref["prefixes"]:
        df = df.loc[~df[col].str.lower().str.startswith(prefix)]

    for pat in ref["boiler_plate"]:
        df[col] = df[col].str.replace(f"^{pat}", "", n=1, case=False, regex=True)

    removal_chars = string.punctuation + string.whitespace
    df[col] = df[col].str.lstrip(removal_chars)
    df[col] = df[col].str.split().str.join(" ")
    df[col] = df[col].str.strip()

    return df


def process_texts(df, min_char_len=110):
    """Clean and combine title and abstract texts.

    Args:
        df(pd.DataFrame): Dataset containing AwardTitle and AwardAbstract str columns.

    Returns:
        pd.DataFrame: Returns dataframe with cleaned and combined AllText str column.

    """
    df = clean_text_column(df.copy(), "AwardTitle", "title")
    df = clean_text_column(df.copy(), "AwardAbstract", "abstract")

    df["AllText"] = df["AwardTitle"].fillna("") + " " + df["AwardAbstract"].fillna("")
    df["AllText"] = df["AllText"].str.strip()

    df = df.loc[df["AllText"].str.len() >= min_char_len].copy()

    return df


def combine_datasets(ukhra_df, nihr_df):
    """Concatonates UKHRA and NIHR datasets into a single dataset.

    Removes duplicates based on NIHR organisational reference code.

    Args:
        ukhra_df: UKHRA dataset.
        nihr_df: NIHR dataset.

    Returns:
        pd.DataFrame: Combined dataset.

    """
    nihr_refs = ukhra_df.loc[
        ukhra_df["FundingOrganisation"] == "Department of Health and Social Care"
    ]["OrganisationReference"]

    nihr_df = nihr_df.loc[nihr_df["OrganisationReference"].isin(nihr_refs)]

    print("Combining and cleaning datasets...")
    df = pd.concat([ukhra_df, nihr_df], ignore_index=True)

    return df


def build_dataset():
    """Builds single cleaned dataset from downloaded files"""
    print("Loading UKHRA datasets...")
    combined_ukhra_df = load_combined_ukhra_datasets()
    print("Loading NIHR datasets...")
    nihr_df = read_nihr_dataset()

    df = combine_datasets(combined_ukhra_df, nihr_df)
    df["OrganisationReference"] = df["OrganisationReference"].astype(str)
    df["index"] = df.index

    df.to_parquet("data/clean/pre_clean.parquet", index=False)
    print(df.shape)

    df = process_texts(df)
    print(df.shape)
    df = deduplicate(df)
    print(df.shape)

    df["HC"] = hc_rename(df["HC"])

    # Mixed org data types cause a pyarrow error when saving to parquet.
    df["OrganisationReference"] = df["OrganisationReference"].astype(str)
    df.to_parquet("data/clean/clean.parquet", index=False)


if __name__ == "__main__":
    build_dataset()
