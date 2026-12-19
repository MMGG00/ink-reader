# ink-reader

Draw a digit in the browser and a neural network I trained reads it.

The model is a small CNN in PyTorch, trained on MNIST (60,000 handwritten digits). It gets about 99 out of 100 test digits right. A FastAPI server sends each drawing to the model and returns its guess.

Built while learning PyTorch, with Claude as a tutor;

## Files

- `ink_reader/reader.py`: loads MNIST, defines the CNN, trains it, saves it
- `ink_reader/app.py`: FastAPI server with one route, `POST /guess`
- `ink_reader/pad.html`: the drawing page
- `requirements.txt`: the Python packages it needs

## How to run

Put the 4 MNIST `.gz` files in `data/mnist/`, then from the repo root:

```
pip install -r requirements.txt
python -m ink_reader.reader
python -m uvicorn ink_reader.app:app --port 8080
```

Open http://127.0.0.1:8080 and draw.

## Next

Docker, then running it in the cloud.
