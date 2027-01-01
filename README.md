# Neural network test

**Try it: [neural-network-test.streamlit.app](https://neural-network-test.streamlit.app)**

Draw a digit and watch a neural network read it. The network turns slowly in 3D, and the signal lights up green on its way from your drawing to the answer.

- **Network:** 784 pixels, 256 ReLU neurons, 10 softmax outputs. Forward pass, backpropagation and the Adam optimizer are written from scratch in NumPy, in [train.py](train.py).
- **Result:** 99.0% of the 10,000 MNIST test digits, which it never saw in training.
- **Page:** [digits.html](digits.html) holds the trained weights and runs the network in the browser, with no libraries.

## Run it

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Or open `digits.html` in a browser. It works offline.

## Train it again

Save [mnist.npz](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) (11 MB) as `mnist/mnist.npz`, then run:

```
python train.py
```

It takes about 30 seconds and writes the new weights into `digits.html`.
