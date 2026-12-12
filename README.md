# ink-reader

Reads handwriting with a neural network I built and am learning from scratch.

Right now it reads handwritten digits (0 to 9) from the MNIST dataset. Later it may read letters and words too.

I'm building it one step at a time so I understand every part.

## Plan

1. `reader.py`: loads MNIST and trains the model that reads the digits (PyTorch)
2. `app.py`: a small API you can send a drawing to and get the digit back
3. Later: a database, Docker, automatic checks on GitHub, and running it in the cloud

## Folders

- `ink_reader/`: the project's code goes here
- `requirements.txt`: the Python packages it needs

## How to run

The code isn't here yet. Once it is:

```
pip install -r requirements.txt
python ink_reader/reader.py
```
