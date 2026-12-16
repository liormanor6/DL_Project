# code for EDA
from sklearn.manifold import TSNE
from transformers import Wav2Vec2Model
from transformers import AutoConfig
import matplotlib.pyplot as plt
import random
import torch
import numpy as np
import seaborn as sns # type: ignore
from matplotlib.patches import Patch


def get_ds_splits_and_ordered_names(dataset: dict):
    # get splits and dataset names, datasets in every split first, then the rest
    splits = list(dataset.keys()) # get test, train , val
    ds_names = set()

    for split in splits:
        ds_names.update(dataset[split].keys()) # get datasets included in data, jsut once

    all_splits = []
    some_splits = []
    for name in sorted(ds_names):
        if all(name in dataset[s] for s in splits):
            all_splits.append(name)
        else:
            some_splits.append(name)

    ds_names = all_splits + some_splits

    return splits, ds_names

def plot_tsne(datasets: dict, model_name: str, labels: list[str], model=None, layer=6, n_clips=150):
    # Plot the embeddingd w TSNE to see how data is grouped
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)
    model.eval()

    embeddings = []
    dataset_names = []
    emotions = []

    for name, ds in datasets.items(): # get name of dataset and its data
        # pick some random clips from each dataset, n_clips is either what was set or length of dataset, whaever is less
        curr_n_clips = min(n_clips, len(ds))
        indices = random.Random(51).sample(range(len(ds)), curr_n_clips)

        for i in indices:
            clip = ds[i] # get clip, includes data (input_values) and label (emotion)
            audio = np.array(clip["input_values"], dtype=np.float32) # get audio as array first
            audio = torch.tensor(audio) # convert audio to tensor
            audio = audio.unsqueeze(0).to(device) # add the batch dimension
    
            with torch.no_grad():
                outputs = model(audio, output_hidden_states=True)

                # take one layer and average over time to get one vector per clip
                # outputs.hidden_states[layer].shape -> batch size, clip frames/tokens, hidden size
                vector = outputs.hidden_states[layer].mean(dim=1) # get average feature val in hidden dim over each frame, now it's batch size, hidden size
            embeddings.append(vector[0].cpu().numpy()) # add the hidden layer values to embeddings list
            dataset_names.append(name) # add name of dataset this was from to list
            emotions.append(labels[int(clip["label"])]) # add correct emotion this was to lsit

    # squash the 768 numbers (default hidden size) per clip down to 2 so we can plot them
    perplexity = min(30, len(embeddings) // 4) # varies distance between points and uses nearest neighbors 
    # when deciding where to place points, lower if smaller ds sample
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=51) # 2d
    points = tsne.fit_transform(np.array(embeddings)) # transforms embeddings into 2d vals per clip in embeddings arr

    # ax1 - colored by dataset | ax2 - colored by emotion
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    title_size = 18
    suptitle_size = 20
    legend_size = 15
    tick_size = 12

    fig.suptitle(model_name, fontsize=suptitle_size)

    for name in set(dataset_names):
        mask = np.array(dataset_names) == name # only get points for curr ds name, w masking
        ax1.scatter(points[mask, 0], points[mask, 1], s=8, label=name) # apply mask and plot

    ax1.set_title(f"layer {layer} - colored by dataset", fontsize=title_size)
    ax1.legend(fontsize=legend_size, 
                markerscale=4,
                loc='upper center', 
                bbox_to_anchor=(0.5, -0.05),
                ncol=3)
    ax1.tick_params(labelsize=tick_size)

    for emotion in set(emotions): # do same here but for emotions
        mask = np.array(emotions) == emotion
        ax2.scatter(points[mask, 0], points[mask, 1], s=8, label=emotion)

    ax2.set_title(f"layer {layer} - colored by emotion", fontsize=title_size)
    ax2.legend(fontsize=legend_size, 
                markerscale=4,
                loc='upper center', 
                bbox_to_anchor=(0.5, -0.05),
                ncol=3)
    ax2.tick_params(labelsize=tick_size)

    plt.tight_layout()
    plt.show()

def plot_clip_length_by_ds_split(dataset: dict, max_seconds: int):
    # Plot clip lengths (greatest length will be the max second input, but want to check for length dist)
    splits, ds_names = get_ds_splits_and_ordered_names(dataset)

    fig, axes = plt.subplots(nrows=len(ds_names), ncols=len(splits), 
                             figsize=(18, 2.5 * len(ds_names))) # one row per ds, one col per split

    # add data dist to fig to each axes
    for col, split in enumerate(splits):
        for row, name in enumerate(ds_names):
            ax = axes[row, col]
            
            # split name above the top row
            if row == 0:
                ax.text(0.5, 1.5, split, transform=ax.transAxes, 
                        ha="center", 
                        fontsize=14, fontweight="bold")

            # dataset name left of the first column
            if col == 0:
                ax.text(-0.1, 0.5, name, transform=ax.transAxes, 
                        ha="right", va="center", 
                        rotation=90, 
                        fontsize=12, fontweight="bold")
                
            data = dataset[split].get(name)

            if data is not None:
                seconds = np.array(data["seconds"])
                ax.hist(seconds, bins=40)
                # ax.set_title(f"{split} - {name}\nmedian {np.median(seconds):.1f}s, "
                #             f"min {np.min(seconds):.1f}s, max {np.max(seconds):.1f}s, \n"
                #             f"at {max_seconds}s cap: {(seconds >= max_seconds - 0.01).mean():.0%}", fontsize=9)
                ax.set_title(f"median {np.median(seconds):.1f}s, "
                            f"min {np.min(seconds):.1f}s, max {np.max(seconds):.1f}s, \n"
                            f"at {max_seconds}s cap: {(seconds >= max_seconds - 0.01).mean():.0%}", fontsize=9) # rounding w 0.01
            
                ax.set_xlabel("seconds")
            else: # if ds is not in current split, skip and remove from fig
                ax.axis("off")
                ax.text(0.5, 0.5, 
                        f"{name} not in {split}", 
                        ha="center", va="center", 
                        transform=ax.transAxes, 
                        fontsize=12, color="black")

    fig.suptitle("Distribution of Clip Lengths*, by Dataset and Split", fontsize=16, fontweight="bold")
    fig.text(0.05, -0.02, 
             f"* Clip lengths are measured after clips were cut to a max of {max_seconds}s", # cut, clipped?
             ha="left", va="bottom", 
             fontsize=10, style="italic", 
             color="black")
    
    plt.tight_layout()
    plt.show()

def plot_clip_length_by_emotion(dataset: dict, labels: list[str], max_seconds: int):
    # box plot of clip lengths per emotion, one row per ds, one col per split
    # if medians differ a lot between emotions, length could be a shortcut for the model
    splits, ds_names = get_ds_splits_and_ordered_names(dataset)
    
    fig, axes = plt.subplots(nrows=len(ds_names), ncols=len(splits),
                             figsize=(18, 3 * len(ds_names)),
                             squeeze=False, 
                             sharey=True) # same y axis so datasets are comparable

    # add data dist to fig to each axes
    for col, split in enumerate(splits):
        for row, name in enumerate(ds_names):
            ax = axes[row, col]

            # split name above the top row
            if row == 0:
                ax.text(0.5, 1.5, split, transform=ax.transAxes,
                        ha="center",
                        fontsize=14, fontweight="bold")

            # dataset name left of the first column
            if col == 0:
                ax.text(-0.1, 0.5, name, transform=ax.transAxes,
                        ha="right", va="center",
                        rotation=90,
                        fontsize=12, fontweight="bold")

            data = dataset[split].get(name)

            if data is not None:
                seconds = np.array(data["seconds"])
                emotions = np.array(data["label"], dtype=int)

                # group lengths by emotion, skip emotions w no clips but keep their x position
                # will show where emotions are missing
                positions, groups = [], []
                for i in range(len(labels)):
                    mask = emotions == i
                    s = seconds[mask]
                    if len(s) > 0:
                        positions.append(i) # corresponds to int per label
                        groups.append(s) # add seconds for emotion to groups

                ax.boxplot(groups, positions=positions, widths=0.6,
                           flierprops={"markersize": 2}) # small outlier dots
                ax.axhline(max_seconds, ls="--", c="gray", lw=1) # show where clips were cut

                medians = [np.median(g) for g in groups]
                ax.set_title(f"emotion medians range {min(medians):.1f}s - {max(medians):.1f}s "
                             f"(median delta {max(medians) - min(medians):.1f}s)", fontsize=9)

                ax.set_xlim(-0.5, len(labels) - 0.5)
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
                ax.set_ylabel("seconds")
            else: # if ds is not in current split, skip and remove from fig
                ax.axis("off")
                ax.text(0.5, 0.5,
                        f"{name} not in {split}",
                        ha="center", va="center",
                        transform=ax.transAxes,
                        fontsize=12, color="black")

    fig.suptitle("Clip Length* per Emotion, Dataset and Split", fontsize=16, fontweight="bold")
    fig.text(0.05, -0.02,
             f"* Clip lengths are measured after clips were cut to a max of {max_seconds}s",
             ha="left", va="bottom",
             fontsize=10, style="italic",
             color="black")

    plt.tight_layout()
    plt.show()

def plot_emotion_heatmap(dataset: dict, labels: list[str]):
    # rows are datasets, cols are emotions - each row adds up to 100%
    splits, ds_names = get_ds_splits_and_ordered_names(dataset)

    fig, axes = plt.subplots(nrows=1, ncols=len(splits),
                             figsize=(1.1 * len(labels) * len(splits) + 3, 
                                      0.7 * len(ds_names) + 2.5),
                             squeeze=False, constrained_layout=True) # constrained so the shared colorbar fits

    for col, split in enumerate(splits):
        ax = axes[0, col]
        counts = np.full((len(ds_names), len(labels)), np.nan) # nan = ds not in this split, x is emotion, y is ds name

        # populate counts first
        for row, name in enumerate(ds_names):
            data = dataset[split].get(name)
            if data is not None:
                # count clips per emotion, minlength so emotions w 0 clips still get a column
                # will highlight missing emotions
                counts[row] = np.bincount(np.array(data["label"], dtype=int), minlength=len(labels))

        props = counts / counts.sum(axis=1, keepdims=True) # share of each dataset's clips, nan rows stay nan
        
        sns.heatmap(props, ax=ax, cmap="Greens", 
                    vmin=0, vmax=.7,
                    mask=np.isnan(props), 
                    cbar=(col == len(splits) - 1),
                    xticklabels=labels, 
                    yticklabels=ds_names if col == 0 else False)

        # write % and count in each cell
        for row in range(len(ds_names)):
            for inner_col in range(len(labels)):
                if np.isnan(counts[row, inner_col]): # ds not in split, leave cell empty
                    continue
                if counts[row, inner_col] == 0: # missing emotion, mark in RED and bold it
                    ax.text(inner_col+.5, row+.5, "0", 
                            ha="center", va="center",
                            color="red", 
                            fontsize=10, fontweight="bold")
                else:
                    ax.text(inner_col+.5, row+.5, 
                            f"{props[row, inner_col]:.0%}\n({int(counts[row, inner_col])})",
                            ha="center", va="center", 
                            fontsize=8,
                            color="black")

        ax.set_title(split, fontsize=14, fontweight="bold")

    fig.suptitle("Emotion Distribution Heatmap, by Dataset and Split", fontsize=16, fontweight="bold")
    plt.show()

def plot_emotion_counts(dataset: dict, labels: list[str]):
    # bar chart of clip counts per emotion, one bar per dataset
    splits, ds_names = get_ds_splits_and_ordered_names(dataset)

    colors = plt.get_cmap("Set2").colors # nice colors

    fig, axes = plt.subplots(nrows=1, ncols=len(splits),
                             figsize=(6 * len(splits), 5),
                             squeeze=False) # do not not share y

    x = np.arange(len(labels)) # one group of bars per emotion
    width = 0.8 / len(ds_names) # split the group width w datasets

    for col, split in enumerate(splits):
        ax = axes[0, col]

        for i, name in enumerate(ds_names):
            data = dataset[split].get(name)
            if data is None: # ds not in this split, leave its bar slot empty so bars stay lined up
                continue

            # count clips per emotion, minlength so emotions w 0 clips still get a bar slot
            counts = np.bincount(np.array(data["label"], dtype=int), minlength=len(labels))
            offset = (i - (len(ds_names) - 1) / 2) * width # center the group of bars on the tick, move left according to i and sub 1
            ax.bar(x + offset, counts, width, color=colors[i])

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel("clips" if col == 0 else "")
        ax.set_title(split, fontsize=14, fontweight="bold")

    # legend short cut, w reg legend the missing ds wouldnt show up and this is for whole fig
    legend_ticks = []
    for i, name in enumerate(ds_names):
        patch = Patch(color=colors[i], label=name)
        legend_ticks.append(patch)

    fig.legend(handles=legend_ticks, loc="upper center", ncol=len(ds_names),
               bbox_to_anchor=(0.5, 0.9), frameon=False)

    fig.suptitle("Clip Count per Emotion, by Dataset and Split", fontsize=16, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, .9)) # l, b, r, t
    plt.show()

def plot_hidden_layers_pre_trained(dataset, model_name, labels):
    # plot hidden layers from pre-trained model, use plot_tsne directly after fine tuning

    config = AutoConfig.from_pretrained(model_name)
    tsne_model = Wav2Vec2Model.from_pretrained(model_name) # will only work if model is wave2vec I think
    tsne_data = {**dataset["train"], "emonet_bench": dataset["val"]["emonet_bench"]} # use ** to unpack the dict, 
    # jsut use train from all datasets in 'ready'
    # and also add in emonet bench to see where it would lie, since its not in train ds at all

    # for i in range(config.num_hidden_layers+1): # dont skip last layer
    #     plot_tsne(tsne_data, model_name, labels, model=tsne_model, layer=i)
    plot_tsne(tsne_data, model_name+" - Pre-trained Model", labels, model=tsne_model, layer=12)

    # dump everything, it was just for testing
    del tsne_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def plot_hidden_layers_fine_tuned(dataset, model_name, model, labels, layers=[12], use_split="val"):
    tsne_data = dict(dataset[use_split]) # prob shouldnt do train, might be too good results
    for layer in layers:
        plot_tsne(datasets=tsne_data, 
                  model_name=model_name + f" - (split: {use_split})", 
                  labels=labels, 
                  model=model, 
                  layer=layer)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()