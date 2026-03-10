# MNIST Custom Neural Network

A complete, end-to-end digit recognition application featuring a custom-built Neural Network, a FastAPI backend, and an interactive HTML5 Canvas frontend.

## Features

- **Custom Neural Network from Scratch:** Built entirely with NumPy without relying on deep learning frameworks for the core forward and backward propagation logic. Implements a 2-layer perceptron (784 -> 128 -> 10) with ReLU and Softmax activations, L2 regularization, and mini-batch gradient descent.
- **REST API:** A streamlined FastAPI application that loads the pre-trained weights (`model.npz`) and provides a `/predict` endpoint for digit classification.
- **Interactive UI:** A lightweight, vanilla JavaScript frontend (`index.html`) that allows users to quickly draw a digit directly in their browser and see real-time predictions.
- **Image Preprocessing:** Uses Pillow (PIL) to handle transparency, resize canvases to 28x28, apply grayscale conversion, and normalize pixel intensities prior to inference.

## Project Structure

- `NeuralNetwork.py` - The mathematical implementation of the Neural Network architecture.
- `train.py` - Script to fetch the MNIST dataset from Keras, train the custom Neural Network, evaluate accuracy, and save weights into `model.npz`.
- `main.py` - The core FastAPI backend application that bridges the model and the user frontend.
- `index.html` - The frontend UI, providing an interactive drawing canvas.
- `model.npz` - The pre-trained network parameters (weights and biases).

## Requirements

This project requires **Python 3.12+**. 
The exact dependencies are managed via `pyproject.toml`, which includes `fastapi`, `numpy`, `pillow`, `uvicorn`, and `keras` (only used for dataset loading).

## Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/winux125/mnist-server
   cd mnist
   ```

2. Install the necessary dependencies (we recommend using an active virtual environment or a modern tool like `uv`):
   ```bash
   pip install .
   # or explicitly:
   pip install fastapi uvicorn numpy pillow python-multipart keras tensorflow
   ```

## Usage

### 1. Training the Model (Optional)

If you'd like to re-train the model from scratch, simply execute:
```bash
python train.py
```
This script runs the training loop over the MNIST dataset, printing accuracy every 10 epochs. It saves the resulting learned weights as `model.npz`.

### 2. Running the Backend Server

Start the FastAPI prediction server:
```bash
uvicorn main:app --reload
```
The API server will launch locally at `http://127.0.0.1:8000`.

### 3. Using the Web Interface

Open the `index.html` file in your favorite web browser. 
- Use your cursor or trackpad to clearly draw a digit (0 to 9) inside the provided canvas.
- Click the **Распознать** (Predict/Recognize) button to send the drawing to the API.
- The predicted digit will be displayed immediately.
- Use the **Очистить** (Clear) button to wipe the canvas and try another digit.

## Built With

- **Python** & **NumPy** for raw mathematics and matrix operations
- **FastAPI** for fast backend routing
- **HTML5 Canvas**, **CSS**, & **JavaScript** for client-side drawing and requests
