import numpy as np
# Initalise weights and biases
def initialise_parameters(architecture, seed=1):
# Example architecture [9, 16, 8, 6]:
# 9 input neurons (one per feature)
# 16 neurons in the first hidden layer, each taking a weighted sum of the 9 inputs and applying ReLU activation function
# 8 neurons in the second hidden layer, each taking a weighed sum of the 16 outputs from the layer before
# 6 output neurons, one per genre (EDM, latin, pop, R&B, rap, rock). Softmax activation fuction to turn into probabilitie

    # Random number generator with fixed seed 
    random_number_generator = np.random.default_rng(seed)

    parameters = {} # Holds W1, b1, W2, b2 etc.
    
    # Layers = list length - 1 since first number is input and not layer
    number_of_layers = len(architecture) - 1

    for layer in range(1, number_of_layers + 1):

        # The neurons going into layer and coming out of it
        input_neurons = architecture[layer - 1]
        output_neurons = architecture[layer]

        # He Initialisation for hidden layers using ReLU
        # Random values scled by np.sqrt(2/input) to stop the signal getting too big or too small as it goes through layers
        if layer < number_of_layers:
            parameters["W" + str(layer)] = (
                 random_number_generator.standard_normal((input_neurons, output_neurons))
                * np.sqrt(2.0 / input_neurons)
            )

        # Xavier initialisation for the output layer
        # Using np.sqrt(1/input) because the output is softmax
        else:
            parameters["W" + str(layer)] = (
                random_number_generator.standard_normal((input_neurons, output_neurons))
                * np.sqrt(1.0 / input_neurons)
            )

        # Initialise biases to zero
        parameters["b" + str(layer)] = np.zeros(
            (1, output_neurons)
        )
    return parameters

# ReLU Activiation Function
#ReLU activation function - Negative values become zero and Positive values remain unchanged.
def relu(Z):
# Compares each value with 0 and keeps the bigger one
    return np.maximum(0, Z)

# Softmax Activation Function
# Conerts output values into probabilities
def softmax(Z):
    #Each row represents one song. The probabilities across each row sum to 1.
    # Subtract maximum value for numerical stability
    Z_shifted = Z - np.max(Z, axis=1, keepdims=True)
    exp_values = np.exp(Z_shifted)
    
    # Divide each value by row totalso each row adds up to 1
    probabilities = (
        exp_values /
        np.sum(exp_values, axis=1, keepdims=True)
    )
    return probabilities

# Forward Propagation
def forward_propagation(X, parameters):
# Pass input data through the network (hidden = ReLU, output = Softmax)
# Returns predictions (predicted probabilites) and cache = intermediate values needed for backpropagation
    cache = {} # saves Z and A for each layer for the backpropagation
    # Store input data as the first activation
    A = X
    cache["A0"] = A

    # Determine number of layers.  Each layer has W and b so dividng by 2
    number_of_layers = len(parameters) // 2

    for layer in range(1, number_of_layers + 1):
        W = parameters["W" + str(layer)]
        b = parameters["b" + str(layer)]
        
        # Calculate weighted sum
        # @ is matrix multiplication, so (songs x inputs) x (inputs x outputs) + bias
        Z = A @ W + b

        cache["Z" + str(layer)] = Z

        # Hidden layers use ReLU
        if layer < number_of_layers:
            A = relu(Z)
        # Output layer uses Softmax
        else:
            A = softmax(Z)
        cache["A" + str(layer)] = A
    # The final A is output with one probability per genre for each song
    predictions = A
    return predictions, cache

# Categorical Cross Entropy Loss 
def compute_loss(Y, predictions):
# Calculating the categorical cross-entrophy loss. Y = correct one-hot encoded labels. Predictions = predicted probabilities
    # Avoid calculating log(0)
    epsilon = 1e-12 # Safe epsilon rate between 1e-12 to 1e-15 since using NumPy (float64)
    # Squash any value below epsilon, max is 1.0
    predictions = np.clip(
        predictions,
        epsilon,
        1.0
    )

    number_of_samples = Y.shape[0] # Number of rows (songs)
    # Y is 0 except for the correct genre.  Minus sign makes it positive, divide by songs to get average
    loss = -np.sum(
        Y * np.log(predictions)
    ) / number_of_samples
    return loss

# Backpropagation
def backpropagation(Y, parameters, cache):
# Calculates gradients for each weight and bias using backpropagation and chain rule
# Y = one-hot encoded labels, parameters = networks weights and biases, cache = values stored from forward propagation
# Returns gradients = calculated weight and bias gradients    
    gradients = {} # For dW1, db1, dW2, db2 etc.

    number_of_samples = Y.shape[0]
    number_of_layers = len(parameters) // 2

    # Start with the output layer
    A_output = cache["A" + str(number_of_layers)]

    # Derivative of softmax combined with cross-entropy.  Predcitions - Correct Answers
    # Divding by number of songs means the gradients below are averages
    dZ = (A_output - Y) / number_of_samples

    # Work backwards through the network
    for layer in reversed(range(1, number_of_layers + 1)):
        A_previous = cache["A" + str(layer - 1)] # Activation feeding into layer from forward pass)
        W = parameters["W" + str(layer)]  
        dW = A_previous.T @ dZ # Calculate weight gradients. Transpose to match shape with W
        db = np.sum(dZ, axis=0, keepdims=True) # Calculate bias gradients, add up dZ over all songs
        gradients["dW" + str(layer)] = dW
        gradients["db" + str(layer)] = db
        # Calculate gradient for the previous layer
        if layer > 1:
            dA_previous = dZ @ W.T # Pass error back in through the weights
            Z_previous = cache["Z" + str(layer - 1)]
            relu_derivative = (Z_previous > 0).astype(float)  # Derivative of ReLU. 1 when Z > 0, else 0
            dZ = dA_previous * relu_derivative # Chain Rule
    return gradients

# Update parameters using gradient descent
def update_parameters(parameters, gradients, learning_rate):
    number_of_layers = len(parameters) // 2

    for layer in range(1, number_of_layers + 1):
        parameters["W" + str(layer)] -= (
            learning_rate * gradients["dW" + str(layer)]
        )
        parameters["b" + str(layer)] -= (
            learning_rate * gradients["db" + str(layer)]
        )
    return parameters