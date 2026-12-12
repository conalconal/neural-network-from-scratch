import numpy as np
from neural_network import (
    initialise_parameters,
    forward_propagation,
    compute_loss,
    backpropagation,
    update_parameters
)

def train_model(
    X_train,
    Y_train,
    architecture,
    epochs=50, # Number of full passes through the training data
    batch_size=128, # Number of songs sued for each weight update. Powers of 2 convetion (32, 64, 128, 256...)
    learning_rate=0.01, # Step size for gradient descent
    seed=1
):

# Training network using mini-batch gradient descent
# Returns paraments = trained weights and biases, loss_history = training loss after each epoch (full pass through training data)
    random_number_generator = np.random.default_rng(seed)

    # Initialise network parameters
    parameters = initialise_parameters(architecture, seed)

    number_of_samples = X_train.shape[0] # Number of songs in training set
    loss_history = [] # Loss after each epoch

    print("\nStarting Neural Network Training")
    print("Architecture:", architecture)
    print("Epochs:", epochs)
    print("Batch size:", batch_size)
    print("Learning rate:", learning_rate)

    # Training loop, one loop = one epoch
    for epoch in range(epochs):
        # Shuffle training examples.  Permutation gives the row numbers in random order
        shuffled_indices = random_number_generator.permutation(number_of_samples)
        # Same row order used for X and Y so each song keeps the correct genre
        X_shuffled = X_train[shuffled_indices]
        Y_shuffled = Y_train[shuffled_indices]

        # Process mini-batches.  Starts at 0, 128, 256, 384 and keeps adding the batch_size (128)
        for start in range(0, number_of_samples, batch_size):
            end = start + batch_size
            X_batch = X_shuffled[start:end]
            Y_batch = Y_shuffled[start:end]

             # Forward propagation.  Run batch through network, cache saved for backpropagation
            # _ because the predictions aren't needed here, backpropagation gets the output from cache
            _, cache = forward_propagation(
                X_batch, parameters
            )
            # Calculate gradients
            gradients = backpropagation(
                Y_batch, parameters, cache
            )
            # Update weights and biases
            parameters = update_parameters(
                parameters,
                gradients,
                learning_rate
            )
        # Calculate loss across the full training dataset.  It's done once per epoch after all batches using the updated weights
        # _ because cache isn't needed, _ tells to ignore cache
        train_predictions, _ = forward_propagation(
            X_train, parameters
        )
        epoch_loss = compute_loss(Y_train, train_predictions)
        loss_history.append(epoch_loss)

        # Display progress.  Show the first epoch then every 10th
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} "
                f"- Loss: {epoch_loss:.4f}"
            )

    print("\nTraining Complete")
    print("Final training loss:", round(loss_history[-1], 4))
    return parameters, loss_history