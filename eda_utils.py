# code for EDA
from sklearn.manifold import TSNE
from transformers import Wav2Vec2Model
from transformers import AutoConfig
import matplotlib.pyplot as plt
import random
import torch
import numpy as np

def plot_tsne(datasets, model_name, labels, model=None, layer=6, n_clips=150):
    # Plot the embeddingd w TSNE to see how data is grouped
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # use the pretrained Wave2Vec model if no model is passed in
    if model is None:
        model = Wav2Vec2Model.from_pretrained(model_name)
    model = model.to(device)
    model.eval()

    embeddings = []
    dataset_names = []
    emotions = []

    for name, ds in datasets.items(): # get name of dataset and its data
        # pick some random clips from each dataset, n_clips is either what was set or length of dataset, whaever is less
        n_clips = min(n_clips, len(ds))
        indices = random.Random(51).sample(range(len(ds)), n_clips)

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

    for name in set(dataset_names):
        mask = np.array(dataset_names) == name # only get points for curr ds name, w masking
        ax1.scatter(points[mask, 0], points[mask, 1], s=8, label=name) # apply mask and plot
    ax1.set_title(f"Layer {layer} - colored by dataset")
    ax1.legend()

    for emotion in set(emotions): # do same here but for emotions
        mask = np.array(emotions) == emotion
        ax2.scatter(points[mask, 0], points[mask, 1], s=8, label=emotion)
    ax2.set_title(f"Layer {layer} - colored by emotion")
    ax2.legend()

    plt.tight_layout()
    plt.show()

# plot hidden layers
def plot_hidden_layers_pre_trained(dataset, model_name, labels):
    config = AutoConfig.from_pretrained(model_name)
    tsne_model = Wav2Vec2Model.from_pretrained(model_name) # will only work if model is wave2vec I think
    tsne_data = {**dataset["train"], "emonet_bench": dataset["val"]["emonet_bench"]} # use ** to unpack the dict, 
    # jsut use train from all datasets in 'ready'
    # and also add in emonet bench to see where it would lie, since its not in train ds at all

    for i in range(config.num_hidden_layers+1): # dont skip last layer
        plot_tsne(tsne_data, model_name, labels, model=tsne_model, layer=i) 

    # dump everything, it was just for testing
    del tsne_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()