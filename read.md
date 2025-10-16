# Name_generation — brief summary

This repository contains several Jupyter notebooks that implement and experiment with character-level name generation models (from simple bigrams through multi-layer MLPs). All notebooks expect the data file names.txt in the repository root.

Notebooks
- makemore_part1_bigrams.ipynb: builds bigram counts from names.txt, visualizes the transition matrix, computes conditional probabilities and samples names by multinomial sampling from the bigram model.
- makemore_part2_mlp.ipynb: implements a small MLP that uses fixed-size character context (block_size=3) with learned embeddings. Key details: embedding dim ~10, hidden layer 200, cross-entropy loss, training with SGD (lr 0.1 then 0.01). Includes sampling code to generate new names.
- make_more_3.ipynb: earlier experiments with a single hidden layer model and manual batch normalization. Shows training logs, visualizations of activations, and sampling examples.
- make_more_4.ipynb: detailed numerical/analytic gradient checks for BatchNorm and intermediate tensors — used to confirm backward pass correctness when implementing batchnorm by hand.
- make_more_5.ipynb: larger implementation that composes embedding, FlattenConsecutive (to merge consecutive embeddings), multiple linear+BatchNorm+Tanh blocks and final linear output. Trains for many iterations and includes evaluation (train/val loss) and sampling.

Data
- names.txt: newline-separated names used to build datasets. Notebooks create X/Y training examples by sliding a context window and adding a '.' terminator.

Dependencies
- Python 3
- PyTorch (torch)
- matplotlib
- Jupyter / JupyterLab

How to run
1. Open a notebook in Jupyter in the repository root (so it can read names.txt).
2. Run the cells from top to bottom. Training loops include printed progress messages; sampling cells near the end print generated names.
3. To reproduce results, keep the random seeds in the notebooks (they use torch.manual_seed / torch.Generator seeds).

Notes
- Models are implemented from scratch mostly using tensor operations (not torch.nn.Module), so the code is educational and easy to inspect.
- Hyperparameters (embedding size, hidden dims, block_size, learning rate, number of steps) are easy to change at the top of each notebook.
- Use the sampling cells to generate names after training is complete.
