# Spotify Genre Classification: Neural Network from Scratch

Data from: https://github.com/rfordatascience/tidytuesday/blob/main/data/2020/2020-01-21/readme.md 

32,833 songs (26,669 after cleaning) across six genres (EDM, Latin, Pop, R&B, Rap, Rock).
Audio features used: danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence and tempo.

How it works
- Stratified 80/20 train/test split, with features standardised using the training data
- ReLU hidden layers (He initialisation) and a softmax output (Xavier initialisation)
- Categorical cross-entropy loss
- Backpropagation (checked against numerical gradients) and mini-batch gradient descent
- 100 epochs, batch size 128, learning rate 0.05

Results
Three architectures were compared using a validation set taken from the training data.

Model	- Layers	- Validation macro F1	- Test accuracy
- Small	- 9, 16, 8, 6 -	0.496	- 52.56%
- Medium	- 9, 32, 16, 6	- 0.506 -	53.84%
- Large	- 9, 64, 32, 6	- 0.506 -	53.84%

The medium network was chosen. It had the highest validation macro F1 (only just ahead of the large one) and the lowest validation loss, while the large network showed more overfitting.  Random guessing across six genres would score about 16.7%. EDM was the easiest genre to predict (F1 0.68) and Pop the hardest (F1 0.30).

Files
- genre_classifier.ipynb = Full walkthrough with results and plots
- data_exploration.py = Loads and explores the data
- data_preprocessing.py = Cleans, splits, standardises and one-hot encodes the data
- neural_network.py = Weight initialisation, forward propagation, loss, backpropagation and updates
- train.py = Training loop
- evaluate.py = Test loss, accuracy, confusion matrix, precision, recall and F1
- main.py = Runs data checks, preprocessing, training and evaluation for the medium network

Requirements
- Python 3
- NumPy 1.23 or newer (data loading and all the network maths)
- Matplotlib (loss curves and confusion matrix plots)
