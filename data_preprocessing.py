import numpy as np
from data_exploration import get_track_genres
# Features used as inputs to the neural network
Features = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo"
]
# Genre labels used as the classification targets.  Position in the list becomes genre number i.e. EDM=0, Latin=1 etc.
Genres = [
    "edm",
    "latin",
    "pop",
    "r&b",
    "rap",
    "rock"
]
# Remove duplicate tracks with conflicting genre labels
def clean_data(data):

    track_genres = get_track_genres(data)
    # Keep the first row of every track that has only one genre
    keep_indices = []
    already_kept = set()
# Enumerate gives the row number and the track ID for each row.  Only keeps tracks with one genre 
    for index, track_id in enumerate(data["track_id"]):
        if len(track_genres[track_id]) == 1 and track_id not in already_kept:
            keep_indices.append(index)
            already_kept.add(track_id)
            
# Rebuild the dictionary using rows that were kept
    clean_dataset = {
        column_name: column[keep_indices]
        for column_name, column in data.items()
    }

    print("\nData Cleaning")
    print("Original rows:", len(data["track_id"]))
    print("Unique track IDs:", len(track_genres))
    print(
        "Conflicting tracks removed:",
        len(track_genres) - len(keep_indices)
    )
    print("Clean dataset size:", len(keep_indices))
    # Display cleaned genre distribution
    genres, counts = np.unique(
        clean_dataset["playlist_genre"], return_counts=True
    )
    print("\nClean Genre Distribution:")

    for genre, count in zip(genres, counts):
        print(genre, ":", count)
    return clean_dataset

# Convert the dataset into NumPy arrays
def prepare_arrays(data):
# X = inputs, each feature converted from string to float. rows = songs, columns = features
    X = np.column_stack([
        data[feature].astype(float)
        for feature in Features
    ])
# y = targets. Each genre name is swapped for its position in Genres
    y = np.array(
        [Genres.index(genre) for genre in data["playlist_genre"]],
        dtype=int
    )
    return X, y

# Split the dataset into training and testing sets
# The split is stratified to preserve genre proportions
def train_test_split(X, y, test_ratio=0.2, seed=1): # 0.2 ratio = 20% for testing and the rest for training
# Fixed seed to have the same every run
    np.random.seed(seed)
    
    train_indices = []
    test_indices = []
# Split one genre at a time so each genre has the same proportion
    for genre in range(len(Genres)):
        # Row numbers of all songs in this genre
        indices = np.where(y == genre)[0]
        # Shuffle to make it random split
        np.random.shuffle(indices)
        
        test_size = int(len(indices) * test_ratio)
    # first batch is for testing and the rest is for training
        test_indices.extend(indices[:test_size])
        train_indices.extend(indices[test_size:])

    train_indices = np.array(train_indices)
    test_indices = np.array(test_indices)
    # Shuffl to stop rows being grouped by genre
    np.random.shuffle(train_indices)
    np.random.shuffle(test_indices)
# Using the row numbeers to pull out the data
    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    return X_train, X_test, y_train, y_test

# Standardise the input features
def standardise_data(X_train, X_test):

    # Calculate mean and standard deviation using training data only
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)

    # Prevent division by zero
    std[std == 0] = 1
    # (value - mean) / std for every feature
    X_train_scaled = (X_train - mean) / std
    X_test_scaled = (X_test - mean) / std

    return X_train_scaled, X_test_scaled, mean, std

# Convert genre labels into one hot encoded vectors. 'hot' = 1, rest is 0. Used to remove false ranking
def one_hot_encode(y):
    encoded = np.zeros((len(y), len(Genres))) # one row per song, one column per genre
    for i, genre in enumerate(y):
        encoded[i, genre] = 1
    return encoded