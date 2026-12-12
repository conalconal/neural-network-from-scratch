import numpy as np
from neural_network import forward_propagation
from data_preprocessing import Genres, one_hot_encode

def evaluate_model(X_test, y_test, parameters):

    # Convert integer labels into one-hot encoding. Loss can compare against the predicted probabilities
    Y_test = one_hot_encode(y_test)
    
    # Make predictions. Test songs go through the trained network
    # _ because cache isn't needed, _ tells to ignore cache
    probabilities, _ = forward_propagation(
        X_test, parameters
    )
    #np.argmax picks the column with the highest probabilitiy for wach song (axis=1 = across the row).  Column nummber is predicted genre
    predicted_labels = np.argmax(probabilities, axis=1)

    # Calculate test loss
    # Same cross-entropy as compute_loss, neural_network.  Clip to avoid log(0), keep only the correct genre's log
    # np.sum across each row gives one value per song, np.mean averages over songs
    test_loss = -np.mean(
        np.sum(Y_test * np.log(
            np.clip(probabilities, 1e-12, 1.0)
        ), axis=1)
    )

    # Calculate accuracy. == gives True/False for each song, mean of these = fraction correct
    accuracy = np.mean(predicted_labels == y_test)
    print("\nModel Evaluation")
    print("Test loss:", round(test_loss, 4))
    print("Test accuracy:", round(accuracy * 100, 2), "%")

    # Confusion matrix
    number_of_classes = len(Genres)
    # 6x6 grid of zeros
    confusion_matrix = np.zeros(
        (number_of_classes, number_of_classes),
        dtype=int
    )
    # For each song add 1 to the cell (actual genre row, predicted genre column)
    # Correct predictions land on the diagonal
    for actual, predicted in zip(y_test, predicted_labels):
        confusion_matrix[actual, predicted] += 1
        
    print("\nConfusion Matrix")
    print("Rows = Actual genre")
    print("Columns = Predicted genre")
    print("Genre order:", Genres)
    print(confusion_matrix)

    # Calculate precision, recall and F1-score
    print("\nClassification Metrics")
    # i is the row/column number for that genre
    for i, genre in enumerate(Genres):
        true_positive = confusion_matrix[i, i] # Songs of this genre correctly predicted (diagonal cell)
        # Column i = everything predicted as this genre - correct genre
        # Songs wrongly labelled as this genre
        false_positive = (
            np.sum(confusion_matrix[:, i]) - true_positive
        )
        # Row i = everything that actually is this genre - correct genre
        # Songs of this genre that the model missed
        false_negative = (
            np.sum(confusion_matrix[i, :]) - true_positive
        )
        # Precision = how many song were predicted of this genre that were right
        # Avoids dividing by 0 if genre was never predicted
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive > 0 else 0
        )
        # Recall = how many songs of this genre were found
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative > 0 else 0
        )
        #F1 score = combines precision and recall
        f1_score = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0
        )
        print(
            f"{genre:6s} | " # 6s pads the genre name to 6 characters
            f"Precision: {precision:.3f} | " # 3f shows 3 decimal places
            f"Recall: {recall:.3f} | "
            f"F1-score: {f1_score:.3f}"
        )
    return accuracy, test_loss, confusion_matrix