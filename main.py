import numpy as np
import matplotlib.pyplot as plt
from data_exploration import (
    load_data,
    explore_data,
    investigate_duplicates
)
from data_preprocessing import (
    Features,
    Genres,
    clean_data,
    prepare_arrays,
    train_test_split,
    standardise_data,
    one_hot_encode
)
from train import train_model
from evaluate import evaluate_model

def main():
    # Load the dataset
    data = load_data("data/spotify_songs.csv")
    
    # Explore the dataset
    explore_data(data)
    investigate_duplicates(data)
    
    # Clean the dataset
    clean_dataset = clean_data(data)
    
    # Prepare NumPy arrays
    X, y = prepare_arrays(clean_dataset)
    print("\nArray Preparation")
    print("Input features shape:", X.shape)
    print("Target labels shape:", y.shape)
    
    # Split into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y
    )
    print("\nTraining and Test Split")
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)
    print("y_train shape:", y_train.shape)
    print("y_test shape:", y_test.shape)

    # Standardise the features
    X_train, X_test, mean, std = standardise_data(
        X_train, X_test
    )
    print("\nStandardisation")
    print(
        "Training feature means:",
        np.round(np.mean(X_train, axis=0), 4)
    )
    print(
        "Training feature standard deviations:",
        np.round(np.std(X_train, axis=0), 4)
    )

    # One-hot encode the labels
    Y_train = one_hot_encode(y_train)
    Y_test = one_hot_encode(y_test)
    print("\nOne-Hot Encoding")
    print("Y_train shape:", Y_train.shape)
    print("Y_test shape:", Y_test.shape)

    print("\nData Preprocessing Complete")

    # Train the neural network
    # Input and output sizes come from the data;
    # the hidden layers are free to change
    # Gives [9, 32, 16, 6] 9 features in, two hidden layers (32 then 16 neruons), 6 genres out
    architecture = [len(Features), 32, 16, len(Genres)]

    parameters, loss_history = train_model(
        X_train,
        Y_train,
        architecture,
        epochs=100, # 100 full passes through training data
        batch_size=128, # 128 songs per wegiht update
        learning_rate=0.05 # Step size for gradient descent
    )
    # Evaluate on the test set. Baseline result for this one architecture, no model selection done here
    evaluate_model(X_test, y_test, parameters)
    
    # Plot the training loss
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(loss_history) + 1), loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Training loss (cross-entropy)")
    plt.title("Training loss per epoch")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# Only runs main() when this file is run directly, not when it's imported
if __name__ == "__main__":
    main()