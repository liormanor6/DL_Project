import torch
import torchaudio
import torchaudio.functional as F
import torchaudio.transforms as T
import torchcodec
import time
import os
from pathlib import Path
from datasets import load_dataset, Audio, Dataset, IterableDatasetDict, ClassLabel, concatenate_datasets, load_from_disk, Features, Value, List
import kagglehub
import soundfile as sf
import pyloudnorm as pyln
import numpy as np
import io
from datasets import concatenate_datasets
from collections import Counter
import evaluate
import numpy as np
from transformers import set_seed, AutoModelForAudioClassification, TrainingArguments, Trainer, AutoFeatureExtractor, EarlyStoppingCallback
from pathlib import Path
import random
import re, json, ast
import pandas as pd
from IPython.display import display
import shutil
from huggingface_hub import HfApi
import torch.nn.functional as nnF   # separate from F
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from transformers import Wav2Vec2Model

class audio_dataset:
    def __init__(self, ds_name: str, ds_load_path: str, ds_parser=None, streamed: bool=False):
        self.ds_name = ds_name
        self.ds_load_path = ds_load_path # like "laion/laions_got_talent"
        self.streamed = streamed
        self.ds_parser = ds_parser

        self.dataset = self.load_audio_dataset(ds_load_path) # handles streamed and local datasets

    def cast_audio_column(self, ds):
        # cast the audio col to an Audio data type
        return ds.cast_column("audio", Audio(decode=False))

    def load_cached_data(self, dataset_path, mapping_func):
        # load in local data with the emotions mapped (unique to dataset, 
        # so mapping_func needs to be passed in)
        audio_files = []
        labels = []
        seen_names = set() # keeps track of only one name, theres duplicate. Should be 1440 according to docs for ravdess, but get 2880 w/o this

        for root, _, files in os.walk(dataset_path):
            for file in files:
                if file.endswith('.wav') and file not in seen_names:
                    mapped_emotion = mapping_func(file)
                    if mapped_emotion != 'unknown':
                        seen_names.add(file)
                        file_path = os.path.join(root, file)
                        audio_files.append(file_path)
                        labels.append(mapped_emotion)
        return audio_files, labels

    ## convert the files to an iterable dataset for consistency
    def files_to_stream(self, audio_files, labels):
        # convert locally stored datasets to streamed/iterable datasets
        data_dict = {"audio": [str(file) for file in audio_files], "label": list(labels)}
        ds = Dataset.from_dict(data_dict)
        return ds.to_iterable_dataset()

    def print_ds_info(self, audio_files, labels):
        # print out length of dataset - files if not streamed, rows if streamed, and total time of samples
        if self.streamed:
            splits = self.dataset.info.splits
            if splits and "train" in splits:
                num_rows = splits["train"].num_examples
            num_rows = "unknown"
            print(f"{self.ds_name}: {num_rows} rows")
        else:
            print(f"{self.ds_name}: {len(audio_files)} files, {len(labels)} labels")
            total_seconds = 0
            for file in audio_files:
                total_seconds += sf.info(file).duration
            print(f"{self.ds_name}: {total_seconds / 3600} hours")

        print(f"{self.ds_name}: {self.dataset}") # print out ds type, features aka column names, and num_shards

    def load_audio_dataset(self):
        # load in an iterable audio dataset

        # if already streamed
        if self.streamed:
            ds = load_dataset(self.ds_load_path, split='train', streaming=True)
        # if locally downloaded
        else:
            ds_path = Path(kagglehub.dataset_download(self.ds_load_path))
            audio_files, labels = self.load_cached_data(ds_path, self.ds_parser)
            self.print_ds_info(audio_files, labels)
            ds = self.files_to_stream(audio_files, labels)

        ds = self.cast_audio_column(ds)

        return ds

    def to_audio_and_raw_label(self, audio_col, label_col, keep=()): # used just for streamed datasets
        # renamed audio and label columns to standardize data
        # use self.dataset instead of ds?
        if isinstance(self.dataset, IterableDatasetDict):
            ds = concatenate_datasets(list(self.dataset.values()))
        else:
            ds = self.dataset

        ds = ds.select_columns(list(keep) + [audio_col, label_col]) # keep only these cols

        if audio_col != "audio": # change audio col name
            ds = ds.rename_column(audio_col, "audio")

        # change label col name
        return ds.rename_column(label_col, "raw_label")