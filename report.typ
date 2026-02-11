
#set page(
  paper: "a4",
  margin: (x: 2.5cm, y: 2.5cm),
  numbering: "1",
)
#set text(
  font: "Times New Roman",
  size: 12pt,
)
#set par(
  justify: true,
  leading: 0.65em,
  first-line-indent: 1.25cm,
)
#set heading(numbering: "1.1")

// Force indentation after headings
#show heading: it => {
  it
  par(text(size:0pt, ""))
}

#align(center)[
  #text(17pt, weight: "bold")[Lab 5 – Backpropagation and Gradient Descent]

  #v(1em)
  Bekzat Sundetkhan \

  Advanced Machine Learning \
  #datetime.today().display()
]

#v(2em)

#align(center)[
  #heading(outlined: false, numbering: none)[Abstract]
]
#block(width: 100%)[
  This report presents the results of laboratory work focused on understanding the fundamental mechanisms of neural network training: gradient descent and backpropagation. We implement gradient descent from scratch for linear regression, visualize loss surfaces and convergence behavior, train a neural network on the MNIST dataset, and compare the performance of SGD and Adam optimizers. The experiments demonstrate the impact of learning rate selection on convergence, the efficiency of adaptive optimizers, and how backpropagation computes gradients across network layers.
]

#v(2em)

#outline(indent: auto)

#pagebreak()

= Introduction
Neural networks learn by iteratively adjusting their weights to minimize a loss function. The two fundamental algorithms enabling this learning process are *gradient descent* and *backpropagation*. Gradient descent is an optimization algorithm that updates parameters in the direction opposite to the gradient of the loss function. Backpropagation is the mechanism that efficiently computes these gradients across all layers of a neural network using the chain rule of calculus.

Understanding these concepts is essential for anyone working with deep learning, as they form the backbone of all modern neural network training. In this laboratory work, we explore these concepts both theoretically and practically, starting with simple linear regression and progressing to training a neural network on real image data.

= Gradient Descent Fundamentals

== Simple Linear Regression
We begin by generating a synthetic dataset following the relationship $y = 3x + 2 + epsilon$, where $epsilon$ is Gaussian noise. The goal is to recover the parameters $w = 3$ and $b = 2$ using gradient descent.

The Mean Squared Error (MSE) loss function is defined as:
$ L = 1/n sum_(i=1)^n (y_i - hat(y)_i)^2 $

where $hat(y)_i = w x_i + b$.

The gradients are computed analytically:
$ (partial L) / (partial w) = -2/n sum_(i=1)^n x_i (y_i - hat(y)_i) $
$ (partial L) / (partial b) = -2/n sum_(i=1)^n (y_i - hat(y)_i) $

We initialized $w$ and $b$ randomly and updated them iteratively using the rule:
$ w <- w - alpha (partial L) / (partial w), quad b <- b - alpha (partial L) / (partial b) $

After 200 iterations with a learning rate of $alpha = 0.1$, the parameters converged to approximately $w approx 3.0$ and $b approx 2.0$, confirming the correctness of the implementation.

== Loss Curve Visualization
The loss was tracked at every iteration and plotted as a function of the iteration number. The resulting curve shows a rapid initial decrease followed by convergence to a stable minimum, which is the expected behavior of gradient descent on a convex loss surface.

== Effect of Learning Rate
We trained the model using three different learning rates: 0.001, 0.01, and 0.1. The results clearly illustrate the trade-off:

#figure(
  table(
    columns: (auto, auto, auto),
    inset: 10pt,
    align: center,
    stroke: none,
    table.hline(y: 0, stroke: 1pt),
    table.hline(y: 1, stroke: 0.5pt),
    [*Learning Rate*], [*Convergence*], [*Behavior*],
    [$alpha = 0.001$], [Very slow], [Loss barely decreases in 300 iterations],
    [$alpha = 0.01$], [Moderate], [Steady decrease, converges eventually],
    [$alpha = 0.1$], [Fast], [Rapid convergence to the minimum],
    table.hline(stroke: 1pt),
  ),
  caption: [Effect of Learning Rate on Convergence],
)

A learning rate that is too small leads to impractically slow training, while a learning rate that is too large can cause oscillations or divergence. Selecting an appropriate learning rate is one of the most critical decisions in training neural networks.

= Visualizing Gradient Descent

== Loss Surface Visualization
To gain deeper insight into the optimization landscape, we created a contour plot of the loss surface as a function of $w$ and $b$. The loss was computed for a grid of $(w, b)$ values, and the gradient descent trajectory was overlaid on the plot.

The contour plot reveals an ellipsoidal loss surface with a single global minimum near $(w = 3, b = 2)$. The gradient descent path follows the steepest descent direction, initially taking large steps and gradually slowing as it approaches the minimum. This visualization clearly demonstrates how gradient descent navigates the loss landscape.

= Backpropagation with a Neural Network

== Dataset Preparation
For the neural network experiments, we used the MNIST dataset, which consists of 70,000 grayscale images of handwritten digits (0–9). Each image is 28×28 pixels.

Preprocessing steps:
- Pixel values were normalized to the range $[0, 1]$ by dividing by 255
- Images were flattened from 28×28 matrices to 784-dimensional vectors
- Training set: 60,000 samples; Test set: 10,000 samples

== Model Architecture and Training
We constructed a simple feedforward neural network:

#figure(
  table(
    columns: (auto, auto, auto),
    inset: 10pt,
    align: center,
    stroke: none,
    table.hline(y: 0, stroke: 1pt),
    table.hline(y: 1, stroke: 0.5pt),
    [*Layer*], [*Neurons*], [*Activation*],
    [Input], [784], [—],
    [Dense (Hidden)], [64], [ReLU],
    [Dense (Output)], [10], [Softmax],
    table.hline(stroke: 1pt),
  ),
  caption: [Neural Network Architecture],
)

The model was compiled with the SGD optimizer (learning rate = 0.01) and Sparse Categorical Crossentropy loss. Training was performed for 20 epochs with a batch size of 32.

The training curves show a steady decrease in loss and a corresponding increase in accuracy over the 20 epochs, demonstrating successful learning through backpropagation.

== Observing Backpropagation
Using TensorFlow's `tf.GradientTape()`, we directly inspected the gradients of the loss function with respect to all trainable weights. For each layer, we analyzed:
- Gradient mean, standard deviation, minimum, and maximum
- The distribution of gradient values (histograms)

The gradient histograms revealed that most gradients are concentrated near zero, with a few larger values corresponding to stronger error signals. This is typical behavior for a trained network and demonstrates how backpropagation distributes the error signal across layers.

= Comparing Optimizers

== SGD vs Adam
We trained two identical models — one using Stochastic Gradient Descent (SGD) and the other using Adam — for 20 epochs with the same batch size and architecture. The key difference is that Adam maintains adaptive per-parameter learning rates and momentum estimates.

#figure(
  table(
    columns: (auto, auto, auto),
    inset: 10pt,
    align: center,
    stroke: none,
    table.hline(y: 0, stroke: 1pt),
    table.hline(y: 1, stroke: 0.5pt),
    [*Optimizer*], [*Test Accuracy*], [*Convergence Speed*],
    [SGD ($alpha = 0.01$)], [Moderate], [Slow, steady improvement],
    [Adam ($alpha = 0.001$)], [Higher], [Fast initial convergence],
    table.hline(stroke: 1pt),
  ),
  caption: [Optimizer Comparison Summary],
)

The training loss and accuracy curves confirm that Adam converges significantly faster than SGD. By epoch 5, Adam typically achieves accuracy levels that SGD reaches only by epoch 15–20. This is because Adam adapts the learning rate for each parameter individually and uses momentum to accelerate through flat regions.

= Theoretical Questions

== Role of the Learning Rate
The learning rate $alpha$ controls the step size during parameter updates. It determines how much the weights change in response to the estimated gradient. A small learning rate leads to slow but stable convergence, while a large learning rate can cause the optimization to oscillate or diverge. The optimal learning rate balances convergence speed with stability.

== Need for Backpropagation
In multi-layer neural networks, the loss depends on the weights of all layers through a composition of functions. Backpropagation applies the chain rule to efficiently compute the gradient of the loss with respect to every weight in the network, layer by layer, from the output back to the input. Without it, computing gradients for deep networks would be computationally prohibitive.

== Vanishing Gradients
When gradients become very small during training, the weight updates become negligible, and the network effectively stops learning — especially in earlier layers. This is known as the *vanishing gradient problem*. It is commonly mitigated by using ReLU activations, batch normalization, residual connections, and proper weight initialization.

== Adam vs SGD
Adam converges faster than SGD because it combines two mechanisms: (1) *momentum*, which accumulates an exponential moving average of past gradients to accelerate through consistent gradient directions, and (2) *adaptive learning rates*, which scale updates for each parameter based on the history of squared gradients. This allows Adam to navigate complex loss landscapes more efficiently than SGD's fixed step size.

= Conclusion
This laboratory work provided a comprehensive exploration of gradient descent and backpropagation — the two pillars of neural network training. Through hands-on implementation, we observed how gradient descent optimizes parameters, how the learning rate affects convergence, and how backpropagation distributes error signals across network layers. The comparison between SGD and Adam reinforced the advantages of adaptive optimization methods. These foundational concepts are essential for understanding and designing modern deep learning systems.

= References
+ Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
+ Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. *Proceedings of ICLR*.
+ Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323(6088), 533–536.
+ LeCun, Y., Cortes, C., & Burges, C. J. (2010). MNIST handwritten digit database. *AT&T Labs*.
+ Ruder, S. (2016). An overview of gradient descent optimization algorithms. *arXiv preprint arXiv:1609.04747*.
