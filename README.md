# Working through *Deep Learning* in PyTorch

My companion exercises for [*Deep Learning*](https://www.deeplearningbook.org/) by Ian Goodfellow, Yoshua Bengio and Aaron Courville start with [Chapter 2, Linear Algebra](https://www.deeplearningbook.org/contents/linear_algebra.html).

[Read the Chapter 2 script](chapter2/chapter2.py) to see tensor shapes, conversions between NumPy and PyTorch, a determinant and an optional CUDA example. The folders for Chapters 3–20 contain only package initializers. Their exercises are still to come.

## Run the examples

From the repository root, use a Python environment with NumPy and PyTorch.

```sh
python -m pip install numpy torch
python chapter2/chapter2.py
```

The examples run on CPU. The last block runs only when PyTorch detects CUDA.

## Predict the output

| Operation | What to check |
| --- | --- |
| Reshape a tensor of shape `(3, 4, 5)` with `view(-1, 1, 1)` | The 60 elements now have shape `(60, 1, 1)`. |
| Round-trip a NumPy array through `torch.from_numpy` and `.numpy()` | The shape stays `(3, 5)`. |
| Take the determinant of `[[2, 3], [1, 2]]` | The result is $2 \times 2 - 3 \times 1 = 1$. |

The script also applies `.T` to a three-dimensional tensor. For an explicit comparison, try `x.permute(2, 1, 0)` to reverse all three axes and `x.transpose(-2, -1)` to swap just the last two.
