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
    def __init__(self, ds_name: str, ds_load_path: str, streamed: bool, label_mapping_func,
                audio_col: str=None, label_col: str=None, keep_cols: list[str]=[]):
        self.ds_name = ds_name
        self.ds_load_path = ds_load_path # like "laion/laions_got_talent"
        self.streamed = streamed
        self.label_mapping_func = label_mapping_func

        self.audio_col = audio_col
        self.label_col = label_col
        self.keep_cols = keep_cols

        if self.streamed and (self.audio_col is None or self.label_col is None):
            raise Exception("The dataset is streamed, but the audio column and/or"
                    " the label columns is not set. This is needed for" 
                    " when the dataset columns are standardized.")

        self.dataset: IterableDatasetDict = None
        
        self.load_audio_dataset() # handles streamed and local datasets

    def cast_audio_column(self):
        # cast the audio col to an Audio data type
        self.dataset = self.dataset.cast_column("audio", Audio(decode=False))

    def load_cached_data(self, dataset_path, mapping_func):
        # load in local data with the emotions mapped (unique to dataset, 
        # so mapping_func needs to be passed in)

        if self.streamed:
            print("This needs to NOT be a streamed dataset to get the target label this way")
    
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
    
    def add_target_label(self, label_mapping_func):
        # only for streamed datasets
        if not self.streamed:
            print("This needs to be a streamed dataset to add the target label this way")

        ds = self.dataset.map(lambda raw: {"label": label_mapping_func(raw)}, 
                              input_columns=["raw_label"],
                              remove_columns=["raw_label"])
        
        self.dataset = ds.filter(lambda label: label is not None, input_columns=["label"])
    
    ## convert the files to an iterable dataset for consistency
    def convert_files_to_stream(self, audio_files, labels):
        # convert locally stored datasets to streamed/iterable datasets
        if self.streamed:
            print("This needs to NOT be a streamed dataset to get the target label this way")

        data_dict = {"audio": [str(file) for file in audio_files], "label": list(labels)}
        ds = Dataset.from_dict(data_dict)
        return ds.to_iterable_dataset()

    def print_ds_info(self, audio_files=None, labels=None):
        # print out length of dataset - files if not streamed, rows if streamed, and total time of samples
        if self.dataset is None:
            print("Dataset var is empty, load in a dataset to print info")
            return

        if self.streamed and audio_files is None and labels is None:
            splits = self.dataset.info.splits
            if splits and "train" in splits:
                num_rows = splits["train"].num_examples
            else:
                num_rows = "unknown"

            print(f"{self.ds_name}: {num_rows} rows")
        else:
            print(f"{self.ds_name}: {len(audio_files)} files, {len(labels)} labels")
            total_seconds = 0
            for file in audio_files:
                total_seconds += sf.info(file).duration
            print(f"{self.ds_name}: {total_seconds / 3600} hours")

        print(f"{self.ds_name}: {self.dataset}") # print out ds type, features aka column names, and num_shards

    def to_audio_and_raw_label(self, audio_col, label_col, keep: list=[]): # used just for streamed datasets
        # renamed audio and label columns to standardize data
        # use self.dataset instead of ds?
        if isinstance(self.dataset, IterableDatasetDict):
            ds = concatenate_datasets(list(self.dataset.values()))
        else:
            ds = self.dataset

        ds = ds.select_columns(list(set(keep)) + [audio_col, label_col]) # keep only these cols

        if audio_col != "audio": # change audio col name
            ds = ds.rename_column(audio_col, "audio")

        # change label col name
        self.dataset = ds.rename_column(label_col, "raw_label")

    def load_audio_dataset(self):
        # load in an iterable audio dataset, returns standardized dataset with
        # all labels matched to mapping function, with columns mapped, and with 
        # audio column cast to Audio

        audio_files, labels = None, None

        # if already streamed
        if self.streamed:
            self.dataset = load_dataset(self.ds_load_path, split='train', streaming=True)
            self.to_audio_and_raw_label(self.audio_col, self.label_col, self.keep_cols)
            self.add_target_label(self.label_mapping_func)
        # if locally downloaded
        else:
            ds_path = Path(kagglehub.dataset_download(self.ds_load_path))
            audio_files, labels = self.load_cached_data(ds_path, self.label_mapping_func) # get outs mapped labels with func input
            self.dataset = self.convert_files_to_stream(audio_files, labels)

        # cast audio col to Audio type
        self.cast_audio_column()
        self.print_ds_info(audio_files, labels)