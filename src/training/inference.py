import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm
from transformers import DataCollatorWithPadding

import utils


class HRCSDataset(torch.utils.data.Dataset):
    """A custom Dataset class for handling encodings and labels for training 
    and evaluation.

    Texts are tokenized without padding; use ``collate_fn`` with the DataLoader
    so each batch is padded only to its own longest sequence.
    """

    def __init__(self, ):
        df = pd.read_csv('data/inference/grant_texts.csv')
        df['title'] = (df['title'].fillna('').astype(str))
        df['title'] = df['title'].str.strip()

        df['research_summary'] = (df['research_summary'].fillna('').astype(str))
        df['research_summary'] = df['research_summary'].replace('null', '')
        df['research_summary'] = df['research_summary'].str.strip()

        df['text'] = df['title'] + ' ' + df['research_summary']
        df['text'] = df['text'].str.split().str.join(" ")

        is_null = df['text'] == ''
        self.null_ids = df.loc[is_null, 'grant_id'].tolist()
        df = df.loc[df['text'].str.strip() != '']

        self.len = df.shape[0]

        tokenizer = AutoTokenizer.from_pretrained('allenai/scibert_scivocab_cased')

        self.index = df['grant_id']

        self.encodings = tokenizer(
            df["text"].tolist(), truncation=True, max_length=512
        )

        self.collate_fn = DataCollatorWithPadding(tokenizer, return_tensors="pt")


    def __getitem__(self, idx):
        return {key: val[idx] for key, val in self.encodings.items()}

    def __len__(self):
        return self.len


def model_evaluation():
    model_path = "data/model//allenai/scibert_scivocab_cased_20261124225518"
    dataset = HRCSDataset()
    """
    loader = DataLoader(
        dataset,
        shuffle=False,
        batch_size=128,
        collate_fn=dataset.collate_fn,
    )

    device = utils.init_device()

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        use_safetensors=True,
        num_labels=21,
        problem_type="multi_label_classification",
        attn_implementation="sdpa"
    )

    model.eval()
    model.to(device)

    threshold_path = Path(model_path, "best_thresholds.json")
    threshold_json = json.loads(threshold_path.read_text())
    thresholds = [float(t) for t in threshold_json["best_thresholds"]]
    thresholds = torch.tensor(thresholds, dtype=torch.float32, device=device)

    all_predictions = []
    with torch.inference_mode():
        for inputs in tqdm(loader, desc="Inference:"):
            inputs = {key: value.to(device) for key, value in inputs.items()}
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(**inputs).logits
            all_predictions.append((torch.sigmoid(logits) >= thresholds).cpu())

    predictions = torch.cat(all_predictions).numpy().astype(int)
    """
    labels = [
        'blood',
        'cancer and neoplasms',
        'cardiovascular',
        'congenital disorders',
        'disputed aetiology and other',
        'ear',
        'eye',
        'generic health relevance',
        'infection',
        'inflammatory and immune system',
        'injuries and accidents',
        'mental health',
        'metabolic and endocrine',
        'musculoskeletal',
        'neurological',
        'oral and gastrointestinal',
        'renal and urogenital',
        'reproductive health and childbirth',
        'respiratory',
        'skin',
        'stroke'
    ]
    """
    predictions = pd.DataFrame(predictions, columns=labels)
    predictions.insert(0, 'grant_id', dataset.index.tolist())
    """
    null_preds = pd.DataFrame(0, index=range(len(dataset.null_ids)), columns=labels)
    null_preds.insert(0, 'grant_id', dataset.null_ids)

    predictions = pd.read_csv(
        's3://datalabs-data/FEATURE_STORE/hc_classifier_tags/historic_hc_preds_20261130_133124.csv'
    )

    predictions = pd.concat([predictions, null_preds], ignore_index=True)

    predictions.to_csv(
        's3://datalabs-data/FEATURE_STORE/hc_classifier_tags/historic_hc_preds_nulls.csv',
        index=False
    )

    print(predictions)


if __name__ == '__main__':
    model_evaluation()
