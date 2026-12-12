import numpy as np
# Load dataset
# Reads CSV and retrns a dictionary of column name
def load_data(filename):
    source = np.loadtxt(
        filename,
        dtype=str, # Keep data type as string
        delimiter=",", # Cells sepearated by commas
        quotechar='"', # Handles song names that have comma or quotes
        comments=None, # Stops # in a song name being treated as a comment
        encoding="utf-8-sig" # Removes hidden characters 
    )
    header = source[0] # First row of file (column names)
    rows = source[1:] # Rows of data
    # Build the dictionary. For each column name with poition i
    # str(name) turns numpy strings into plain Python string
    return {str(name): rows[:, i] for i, name in enumerate(header)}

# Build a lookup of every genre label attached to each track ID
# tolist() to convert numpy arays to Python list. Zip goes through each list
def get_track_genres(data):
    track_genres = {} # Empty dictionary
    for track_id, genre in zip(
    data["track_id"].tolist(),
    data["playlist_genre"].tolist()
    ): 
        # Start with empty set.  Using set since it only keeps unique values
        if track_id not in track_genres:
            track_genres[track_id] = set()
        track_genres[track_id].add(genre)
    return track_genres 

# Explore the dataset
def explore_data(data):

    print("\nDataset Overview")
    print("Number of rows:", len(data["track_id"]))
    print("Number of columns:", len(data))
    print("\nColumn Names:")
    print(list(data.keys()))
    # Genre distribution
    print("\nGenre Distribution:")
# np.unique returns distinct genre labels
    genres, counts = np.unique(
        data["playlist_genre"], return_counts=True
    )
    # Pair each genre with its count
    for genre, count in zip(genres, counts):
        print(genre, ":", count)

    # Check for missing values
    print("\nMissing Values:")
    
# Column == "" comapres every cell to empty string to give array of true/false. np.sum counts the trues
    for column_name, column in data.items():
        missing = np.sum(column == "")
        if missing > 0:
            print(column_name, ":", missing)

# Investigate duplicate tracks
def investigate_duplicates(data):

    # Count appearances of each track ID
    track_ids, track_counts = np.unique(
        data["track_id"], return_counts=True
    )
    # Identify repeated track IDs
    repeated_tracks = track_ids[track_counts > 1]
    # Store all genres associated with each track ID
    track_genres = get_track_genres(data)

    # Identify tracks with conflicting genres (song with more than one genre)
    conflicting_tracks = {
        track_id: genres
        for track_id, genres in track_genres.items()
        if len(genres) > 1
    }
    print("\nDuplicate Track Investigation")
    print(
        "Number of repeated track IDs:",
        len(repeated_tracks)
    )
    print(
        "Number of tracks with conflicting genres:",
        len(conflicting_tracks)
    )
   # print("\nExamples of conflicting genres:")
# Makes the dictionary items indexable
  #  for track_id, genres in list(conflicting_tracks.items())[:10]:
   #     print(track_id, ":", genres)
    # Count unique tracks with only one genre
    single_genres = [
        next(iter(genres))
        for genres in track_genres.values()
        if len(genres) == 1
    ]
    # Count how many tracks have single_genre
    genres, counts = np.unique(single_genres, return_counts=True)
    
    print("\nUnique Tracks With One Genre:")
    for genre, count in zip(genres, counts):
        print(genre, ":", count)