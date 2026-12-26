# (CS 188) Project 5: Machine Learning








## Introduction

Project 5 from UC Berkeley CS188 (Fall 2026).




## Question 1:

Before starting this part, be sure you have `pytorch`, `numpy` and `matplotlib` installed!

In this part, you will implement a binary perceptron. Your task will be to complete the implementation of the `PerceptronModel` class in `models.py` and `train_perceptron` in `train.py`.

For the perceptron, the output labels will be either `1` or `−1`, meaning that data points `(x, y)` from the dataset will have `y` be a `torch.Tensor` that contains either `1` or `−1` as its entries.

Your tasks are to:

- Fill out the `init(self, dimensions)` function. This should initialize the weight parameter in `PerceptronModel`. Note that here, you should make sure that your weight variable is saved as a `Parameter()` object of dimension 1 by `dimensions`. This is so that our autograder, as well as pytorch, recognize your weight as a parameter of your model.
- Implement the `forward(self, x)` method. This should compute the dot product of the stored weight vector and the given input, returning an `Tensor` object.
- Implement `get_prediction(self, x)`, which should return `1` if the dot product is non-negative or `−1` otherwise.
- Write the `train_perceptron` method in `train.py`. This should repeatedly loop over the data set and make updates on examples that are misclassified. When an entire pass over the data set is completed without making any mistakes, 100% training accuracy has been achieved, and training can terminate. Note that you can call the `forward` method of a model by `model(data)` instead of `model.forward(data)`.
- Luckily, Pytorch makes it easy to run operations on tensors. If you would like to update your weight by some tensor `direction` and a constant `magnitude`, you can do it as follows: `self.w += direction * magnitude`

For this question, as well as all of the remaining ones, every batch returned by the DataLoader will be a dictionary in the form: {‘x’:features, ‘label’:label} with label being the value(s) we want to predict based off of the features.

To test your implementation, run the autograder:

```bash
python autograder.py -q q1
```

To run without graphics:

```bash
python autograder.py -q q1 --no-graphics
```





## Question 2: Non-linear Regression

For this question, you will train a neural network to approximate $\sin(x)$ over $[-2\pi, 2\pi]$.

You will need to complete the implementation of the `RegressionModel` class in `models.py`, the `train_regression` method in `train.py`, and the `regression_loss` method in `losses.py`. For this problem, a relatively simple architecture should suffice. Use `mse_loss` as your loss.

Your tasks are to:

- Implement `RegressionModel.__init__` with any needed initialization.
- Implement `RegressionModel.forward` to return a `batch_size` by `1` node that represents your model’s prediction.
- Implement `regression_loss` to return a loss for given predicted outputs and target outputs.
- Implement `train_regression`, which should train your model using gradient-based updates.

```bash
python autograder.py -q q2
```



## Question 3: Digit Classification

For this question, you will train a network to classify handwritten digits from the MNIST dataset.

Each digit is of size `28` by `28` pixels, the values of which are stored in a `784`-dimensional vector of floating point numbers. Each output we provide is a `10`-dimensional vector which has zeros in all positions, except for a one in the position corresponding to the correct class of the digit.

Complete the implementation of the `DigitClassificationModel` class in `models.py`, the `train_digitclassifier` method in `train.py`, and the `digitclassifier_loss` in `losses.py`. The return value from `DigitClassificationModel.forward()` should be a `batch_size` by `10` node containing scores, where higher scores indicate a higher probability of a digit belonging to a particular class (0-9). You should use `cross_entropy` as your loss. Do not put a ReLU activation in the last linear layer of the network.

For both this question and Q4, in addition to training data, there is also validation data and a test set. You can use `dataset.get_validation_accuracy()` to compute validation accuracy for your model, which can be useful when deciding whether to stop training. The test set will be used by the autograder.

To test your implementation, run the autograder:

```bash
python autograder.py -q q3
```



## Question 4: Language Identification

Language identification is the task of figuring out, given a piece of text, what language the text is written in. For example, your browser might be able to detect if you’ve visited a page in a foreign language and offer to translate it for you. Here is an example from Chrome (which uses a neural network to implement this feature):

<img src="Project%205%20_%20CS%20188%20Fall%202026_files/ml_chrome_translate_fVqL.png" alt="Screenshot of translate feature in browser" width="400">

In this project, we’re going to build a smaller neural network model that identifies language for one word at a time. Our dataset consists of words in five languages, such as the table below:

| Word | Language |
| --- | --- |
| discussed | English |
| eternidad | Spanish |
| itseänne | Finnish |
| paleis | Dutch |
| mieszkać | Polish |

Different words consist of different numbers of letters, so our model needs to have an architecture that can handle variable-length inputs. Instead of a single input $x$ (like in the previous questions), we’ll have a separate input for each character in the word: $x_0,x_1,\cdots,x_{L-1}$ where $L$ is the length of the word. We’ll start by applying a network $f_{\text{initial}}$ that is just like the networks in the previous problems. It accepts its input $x_0$ and computes an output vector $h_1$ of dimensionality $d$:

```math
h_1 = f_{\text{initial}}(x_0)
```

Next, we’ll combine the output of the previous step with the next letter in the word, generating a vector summary of the the first two letters of the word. To do this, we’ll apply a sub-network that accepts a letter and outputs a hidden state, but now also depends on the previous hidden state $h_1$. We denote this sub-network as $f$.

```math
h_2 = f(h_1, x_1)
```

This pattern continues for all letters in the input word, where the hidden state at each step summarizes all the letters the network has processed thus far:

```math
\begin{gathered}
h_3 = f(h_2, x_2) \cr
\vdots
\end{gathered}
```

Throughout these computations, the function $f(\cdot, \cdot)$ is the same piece of neural network and uses the same trainable parameters; $f_{\text{initial}}$ will also share some of the same parameters as $f(\cdot, \cdot)$. In this way, the parameters used when processing words of different length are all shared. You can implement this using a for loop over the provided inputs `xs`, where each iteration of the loop computes either $f_{\text{initial}}$ or $f$.

The technique described above is called a Recurrent Neural Network (RNN). A schematic diagram of the RNN is shown below:

<img src="Project%205%20_%20CS%20188%20Fall%202026_files/ml_rnn_fVqL.png" alt="RNN diagram" width="400">

Here, an RNN is used to encode the word “cat” into a fixed-size vector $h_3$.

After the RNN has processed the full length of the input, it has encoded the arbitrary-length input word into a fixed-size vector $h_L$, where $L$ is the length of the word. This vector summary of the input word can now be fed through additional output transformation layers to generate classification scores for the word’s language identity.

### Batching

Although the above equations are in terms of a single word, in practice you must use batches of words for efficiency. For simplicity, our code in the project ensures that all words within a single batch have the same length. In batched form, a hidden state $h_i$ is replaced with the matrix $H_i$ of dimensionality `batch_size` by `d`.

### Design Tips

The design of the recurrent function $f(\cdot, \cdot)$ is the primary challenge for this task. Here are some tips:

- The input characters are one-hot encoded with dimensionality `self.num_chars`, i.e. a vector with a 1 at index 0 represents the letter `a`.
- Start with an architecture $f_{\text{initial}}(x)$ of your choice similar to the previous questions, as long as it has at least one non-linearity.
- You should use the following method of constructing $f(\cdot, \cdot)$ given $f_{\text{initial}}(x)$. The first transformation layer of $f_{\text{initial}}$ will begin by multiplying the vector $x_0$ by some weight matrix $\mathbf{W_x}$ to produce $z_0 = x_0 \cdot \mathbf{W_x}$. For subsequent letters, you should replace this computation with $z_i=x_i \cdot \mathbf{W_x} + h_i \cdot \mathbf{W_{\text{hidden}}}$ using an addition operation. In other words, you should replace a computation of the form `z0 = self.Layer1(x, W)` with a computation of the form `self.Layer1(x) + self.Layer2(x)`.
- If done correctly, the resulting function $f(x_i, h_i) = g(z_i) = g(z_{x_i, h_i})$ will be non-linear in both $x$ and $h$.
- The hidden size `d` should be sufficiently large.
- Start with a shallow network for $f$, and figure out good values for the hidden size and learning rate before you make the network deeper. If you start with a deep network right away you will have exponentially more hyperparameter combinations, and getting any single hyperparameter wrong can cause your performance to suffer dramatically.

### Your task

Complete the implementation of the `LanguageIDModel` class in `models.py`, the `train_langaugeid` method in `train.py`, and the `languageid_loss` method in `losses.py`.

To receive full points on this problem, your architecture should be able to achieve an accuracy of at least 81% on the test set.

To test your implementation, run the autograder:

```bash
python autograder.py -q q4
```




## Question 5: Convolutional Neural Networks

Oftentimes when training a neural network, it becomes necessary to use layers more advanced than the simple Linear layers that you’ve been using. One common type of layer is a Convolutional Layer. Convolutional layers make it easier to take spatial information into account when training on multi-dimentional inputs. For example, consider the following Input:

```math
\text{Input} = \begin{bmatrix}
x_{11} & x_{12} & x_{13} & \dots  & x_{1n} \cr
x_{21} & x_{22} & x_{23} & \dots  & x_{2n} \cr
\vdots & \vdots & \vdots & \ddots & \vdots \cr
x_{d1} & x_{d2} & x_{d3} & \dots  & x_{dn}
\end{bmatrix}
```

If we were to use a linear layer, similar to what was done in Question 2, in order to feed this input into your neural network you would have to flatten it into the following form:

```math
\text{Input} = \begin{bmatrix}
x_{11} & x_{12} & x_{13} & \dots & x_{1n} & \dots & x_{dn}
\end{bmatrix}
```

But in some problems, such as image classification, it’s a lot easier to recognize what an image is if you are looking at the original 2-dimentional form. This is where Convolutional layers come in to play.

Rather than having a weight be a 1-dimentional vector, a 2d Convolutional layer would store a weight as a 2d matrix:

```math
\text{Weights} = \begin{bmatrix}
w_{11} & w_{12} \cr
w_{21} & w_{22}
\end{bmatrix}
```

And when given some input, the layer then convolves the input matrix with the output matrix. After doing this, a Convolutional Neural Network can then make the output of a convolutional layer 1-dimensional and passes it through linear layers before returning the final output.

A 2d convolution can be defined as follows:

```math
\text{Output} = \begin{bmatrix}
a_{11} & a_{12} & a_{13} & \dots  & a_{1n} \cr
a_{21} & a_{22} & a_{23} & \dots  & a_{2n} \cr
\vdots & \vdots & \vdots & \ddots & \vdots \cr
a_{d1} & a_{d2} & a_{d3} & \dots  & a_{dn}
\end{bmatrix}
```

Where $a_{ij}$ is created by performing an element wise multiplication of the Weights matrix and the section of the input matrix that begins at $x_{ij}$ and has the same width and height as the Weights matrix. We then take the sum of the resulting matrix to calculate $a_{ij}$. For example, if we wanted to find $a_{22}$, we would multiply Weights by the following matrix:

```math
\begin{bmatrix}
x_{22} & x_{23} \cr
x_{32} & x_{33}
\end{bmatrix}
```

to get

```math
\begin{bmatrix}
x_{22} \cdot w_{11} & x_{23} \cdot w_{12} \cr
x_{32} \cdot w_{21} & x_{33} \cdot w_{22}
\end{bmatrix}
```

before taking the sum of this matrix $a_{22} = x_{22} \cdot w_{11} + x_{23} \cdot w_{12} + x_{32} \cdot w_{21} + x_{33} \cdot w_{22}$.

Sometimes when applying a convolution, the Input matrix is padded with $0$’s to ensure that the output and input matrix can be the same size. However, in this question that is not required. As a result, your output matrix should be smaller than your input matrix.

Your task is to first fill out the Convolve function in `models.py`. This function takes in an input matrix and weight matrix, and Convolves the two. Note that it is guaranteed that the input matrix will always be larger than the weights matrix and will always be passed in one at a time, so you do not have to ensure your function can convolve multiple inputs at the same time.

After doing this, complete the DigitConvolutionalModel() class in `models.py`, the `train_digitconvolution` method in `train.py`, and the `digitconvolution_loss` in `losses.py`. You can reuse much of your code from question 3 here.

The autograder will first check your convolve function to ensure that it correctly calculates the convolution of two matrices. It will then test your model to see if it can achieve and accuracy of 80\% on a greatly simplified subset MNIST dataset. Since this question is mainly concerned with the Convolve() function that you will be writing, your model should train relatively quick.

In this question, your Convolutional Network will likely run a bit slowly, this is to be expected since packages like Pytorch have optimizations that they use to speed up convolutions. However, this should not affect your final score since we provide you with an easier version of the MNIST dataset to train on.

## Question 6: Attention

Attention is a relatively new concept in machine learning used in tasks such as natural language processing to, in theory, help neural networks learn to prioritize the important parts of a piece of text. In this question, we will implement a type of attention mechanism called “Scaled Dot-Product Attention” which is given by the following formula.

```math
\text{softmax}\left(M\left(\frac{(Q)(K)^{T}}{\sqrt{d_{k}}}\right)\right)(V)
```

Here, $Q, K, V$ are all input matrices, not necessarily vectors. In our case, we will let $Q$, $K$, and $V$ all be equal to the input matrix with a linear layer applied to them, for reasons that will be seen in the next question. The pytorch function `matmul` will have to be used to multiply them. Additionally, $d_{k}$ is the layer size that’s being used. Finally, the notation $A^{T}$ is used to indicate taking the transpose of a matrix. This can be done by switching the 2nd and 3rd dimentions of a matrix using `movedim` as was done in question 4.

Additionally, you will be applying a mask(represented by $M$) to your attention layer. A mask is a boolean matrix which controls which elements in our input that our neural network can look at. In this case we want to implement a causal mask, which prevents the neural network from “looking ahead” to future terms when processing a sequence of characters. More information on how to do this can be found in the skeleton code.




