# Arcane incantation to print all the other targets, from https://stackoverflow.com/a/26339924
help:
	@$(MAKE) -pRrq -f $(lastword $(MAKEFILE_LIST)) : 2>/dev/null | awk -v RS= -F: '/^# File/,/^# \
	Finished Make data base/ {if ($$1 !~ "^[#.]") {print $$1}}' | sort | egrep -v -e '^[^[:alnum:]]' -e '^$@$$'

.PHONY: download_data
download_data:
	mkdir -p data
	mkdir -p data/raw
	mkdir -p data/clean
	wget -O data/raw/ukhra2022.xlsx https://hrcsonline.net/wp-content/uploads/2024/01/UKHRA2022_HRCS_public_dataset_v1-2_30Jan2024.xlsx
	wget -O data/raw/ukhra2018.xlsx https://hrcsonline.net/wp-content/uploads/2020/01/UKHRA2018_HRCS_public_dataset_v1_27Jan2020.xlsx
	wget -O data/raw/ukhra2014.xlsx https://hrcsonline.net/wp-content/uploads/2018/01/UK_Health_Research_Analysis_Data_2014_public_v1_27Oct2015.xlsx
	wget -O data/raw/nihr_all.parquet https://nihr.opendatasoft.com/api/explore/v2.1/catalog/datasets/nihr-summary-view/exports/parquet?lang=en&timezone=Europe%2FLondon
	@echo "Data download complete!"

.PHONY: build_dataset
build_dataset:
	uv run src/data_processing/data_processing.py

.PHONY: train_test_split
train_test_split:
	uv run src/data_processing/train_test_split.py \
		"config/train_config.yaml" \
		"data/clean/clean.parquet" \
		"data/preprocessed"

.PHONY: train
train:
	@if [ -z "${data_path}" ]; then \
        echo "Error: path variable is undefined - please specify as make tests path=<path>"; \
        exit 1; \
    fi
	@echo "Training data directory: ${data_path}"

	uv run src/training/train.py \
		"config/train_config.yaml" \
		"${data_path}/train_no_other.parquet" \
		"${data_path}/val.parquet" \
		"data/model/"

.PHONY: train_ra
train_ra:
	$(MAKE) train data_path="data/preprocessed/ra"

.PHONY: train_ra_top
train_ra_top:
	$(MAKE) train data_path="data/preprocessed/ra_top"

.PHONY: train_hc
train_hc:
	$(MAKE) train data_path="data/preprocessed/hc"

.PHONY: tune_thresholds
tune_thresholds:
	uv run src/training/threshold_optimisation.py \
		"data/model//allenai/scibert_scivocab_uncased_20261208094703"  \
		"data/preprocessed/hc/val.parquet"

.PHONY: train_embedding
train_embedding:
	uv run src/training/embed_features.py \
		"data/model/allenai/scibert_scivocab_cased_20261124225518" \
		"data/preprocessed/hc/train.parquet" \
		"config/train_config.yaml" \
		"data/hc/embeddings/train_embeddings.csv"

.PHONY: val_embedding
val_embedding:
	uv run src/training/embed_features.py \
		"data/model/allenai/scibert_scivocab_cased_20261124225518" \
		"data/preprocessed/hc/val.parquet" \
		"config/train_config.yaml" \
		"data/hc/embeddings/val_embeddings.csv"

.PHONY: train_head
train_head:
	uv run src/training/head.py \
		"data/hc/embeddings/train_embeddings.csv" \
		"data/hc/embeddings/val_embeddings.csv" \
		"data/model/custom_heads/hc"
	    

.PHONY: evaluate_model
evaluate_model:
	uv run src/training/evaluation.py \
	"data/model//allenai/scibert_scivocab_uncased_20261208094703" \
	"data/preprocessed/hc/test.parquet" \
	"config/train_config.yaml" \
	"eg25fig5"
