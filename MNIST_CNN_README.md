# MNIST Handwritten Digit Recognition with CNN, TensorFlow and Keras

A practical deep-learning project that trains a Convolutional Neural
Network (CNN) to recognise handwritten digits from **0 to 9** using the
MNIST dataset and an NVIDIA GPU.

## Project overview

This project demonstrates an end-to-end image-classification workflow
using Python, TensorFlow and Keras. The model learns visual patterns in
28 × 28 grayscale images and predicts which of the ten digits each image
represents.

Demonstrated environment: - TensorFlow 2.22.1 - NVIDIA GeForce RTX 4050
Laptop GPU - Five epochs, batch size 128 - 10% validation split

TensorFlow detected the GPU as `/physical_device:GPU:0`, and a matrix
multiplication test confirmed GPU execution.

## Dataset

MNIST contains 60,000 training images and 10,000 test images. Each image
is 28 × 28 pixels, grayscale, and labelled as a digit from 0 to 9. Keras
downloads the dataset automatically if it is not already cached.

## CNN architecture

  -----------------------------------------------------------------------
  Layer                   Configuration           Purpose
  ----------------------- ----------------------- -----------------------
  Input                   28 × 28 × 1             Accepts a grayscale
                                                  image

  Conv2D                  32 filters, 3 × 3, ReLU Learns edges, curves
                                                  and strokes

  MaxPooling2D            Default 2 × 2           Reduces spatial
                                                  dimensions

  Conv2D                  64 filters, 3 × 3, ReLU Learns more complex
                                                  visual features

  MaxPooling2D            Default 2 × 2           Further downsamples
                                                  feature maps

  Flatten                 ---                     Converts feature maps
                                                  into a vector

  Dense                   128 neurons, ReLU       Learns combinations of
                                                  features

  Dropout                 0.3                     Drops 30% of
                                                  activations during
                                                  training to help reduce
                                                  overfitting

  Dense                   10 neurons, Softmax     Produces probabilities
                                                  for digits 0--9
  -----------------------------------------------------------------------

Convolution filters learn visual patterns; ReLU introduces
non-linearity; max pooling downsamples feature maps; flattening prepares
features for dense layers; and softmax produces a probability for each
digit.

## Complete Python code

Save as `cnn_MNIST_model.py`.

``` python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# 1. Check TensorFlow and GPU
print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))

# 2. Load MNIST dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# 3. Normalise pixel values from [0, 255] to [0, 1]
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# 4. Add the grayscale channel dimension
x_train = x_train[..., None]
x_test = x_test[..., None]

# 5. Build the CNN
model = keras.Sequential([
    keras.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(10, activation="softmax")
])

# 6. Configure training
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 7. Train on the GPU
with tf.device("/GPU:0"):
    model.fit(
        x_train,
        y_train,
        epochs=5,
        batch_size=128,
        validation_split=0.1
    )

# 8. Evaluate on the held-out test dataset
test_loss, test_accuracy = model.evaluate(x_test, y_test)
print("Test accuracy:", test_accuracy)

# 9. Save the trained model
model.save("mnist_gpu_cnn.keras")
print("Model saved successfully!")
```

## Code walkthrough

### 1. Imports and GPU check

`tensorflow` supplies the deep-learning framework, `keras` supplies the
model API, and `layers` provides the neural-network building blocks.
`tf.config.list_physical_devices("GPU")` reports GPUs visible to
TensorFlow.

### 2. Load MNIST

`keras.datasets.mnist.load_data()` returns training images and labels,
followed by test images and labels. Labels are integer class IDs from 0
to 9.

### 3. Normalise pixel values

The original pixels range from 0 to 255. Converting them to `float32`
and dividing by 255 scales the inputs to 0--1, a useful range for
neural-network training.

### 4. Add a channel dimension

The source images have shape `(28, 28)`. `[..., None]` adds the single
grayscale channel, producing `(28, 28, 1)`, the shape expected by this
CNN.

### 5. Build the network

`keras.Sequential` stacks layers in order. The first convolution learns
basic patterns, and the second convolution learns more complex features.
Pooling reduces feature-map dimensions. `Flatten` converts the maps into
a vector, and the dense layer learns how to combine features for
classification. Dropout is active during training to help reduce
overfitting. The final ten-unit softmax layer returns class
probabilities.

### 6. Compile

-   **Adam:** Optimises the model weights using adaptive learning rates.
-   **Sparse categorical cross-entropy:** Measures classification error
    when labels are integer class IDs.
-   **Accuracy:** Measures the proportion of predictions matching the
    labels.

### 7. Train

The code requests GPU 0 using `tf.device("/GPU:0")`. Training runs for
five epochs, with batches of 128 images. Ten percent of the training
data is reserved for validation; this validation subset is separate from
the 10,000-image test set.

### 8. Evaluate

`model.evaluate()` measures performance on the held-out test images
after training. These images are not used for gradient updates.

### 9. Save

`model.save("mnist_gpu_cnn.keras")` stores the trained model in Keras
format. It can later be loaded with:

``` python
loaded_model = keras.models.load_model("mnist_gpu_cnn.keras")
```

## Training results

The demonstrated run produced:

  Metric                  Epoch 1   Epoch 5
  --------------------- --------- ---------
  Training accuracy        92.22%    98.99%
  Training loss            0.2590    0.0327
  Validation accuracy      98.42%    99.07%
  Validation loss          0.0558    0.0345

**Final test accuracy: approximately 99.16%.**

That is approximately 9,916 correctly classified images out of 10,000,
based on the reported rounded accuracy. Exact results can vary slightly
between runs.

## Running on Ubuntu

Activate the virtual environment that contains TensorFlow and the NVIDIA
dependencies:

``` bash
source ~/tf-gpu/bin/activate
```

For the demonstrated environment, configure the pip-installed NVIDIA
library directories and NVVM device-library location in the current
terminal:

``` bash
export LD_LIBRARY_PATH="$(find ~/tf-gpu/lib/python3.12/site-packages/nvidia \
  -type d -name lib 2>/dev/null | paste -sd:):/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH}"

export XLA_FLAGS="--xla_gpu_cuda_data_dir=/home/raj/tf-gpu/lib/python3.12/site-packages/nvidia/cuda_nvcc"
```

Check GPU detection:

``` bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

Run the model:

``` bash
python cnn_MNIST_model.py
```

Monitor GPU utilisation in another terminal:

``` bash
watch -n 1 nvidia-smi
```

**Note:** These library paths are specific to the demonstrated setup.
Update them if your virtual environment or CUDA packages are installed
elsewhere. The script explicitly requests `/GPU:0`, so TensorFlow must
be able to initialise the GPU.

## Output file

After successful training, the script saves:

``` text
mnist_gpu_cnn.keras
```

## Concepts demonstrated

-   Python deep-learning workflow
-   MNIST image classification
-   Image normalisation and tensor dimensions
-   Convolution and feature extraction
-   ReLU activation and max pooling
-   Flattening and dense layers
-   Dropout regularisation
-   Softmax multi-class classification
-   Adam optimisation and cross-entropy loss
-   Training, validation and independent testing
-   NVIDIA GPU execution with TensorFlow
-   Saving and reloading a Keras model

## Conclusion

This project demonstrates a complete CNN image-classification workflow:
loading and preprocessing data, designing a neural network, training
with GPU acceleration, evaluating on held-out data, and saving the
trained model for future use.
