# ink-reader

Draw a digit in the browser and a neural network I trained reads it.

**Live demo:** <https://ink-reader.cloud.run link> (if nobody has used it in a while, the first load can take a few seconds)

The model is a small CNN in PyTorch, trained on MNIST (60,000 handwritten digits). It gets about 99 out of 100 test digits right. A FastAPI server sends each drawing to the model and returns its guess.

Built while learning PyTorch, with Claude as a tutor; I can explain every line.

## Files

- `ink_reader/reader.py`: loads MNIST, defines the CNN, trains it, saves it
- `ink_reader/app.py`: FastAPI server with one route, `POST /guess`
- `ink_reader/pad.html`: the drawing page
- `data/digit_reader.pt`: the trained model
- `Dockerfile`: builds the app into a container

## How to run

With Docker:

```
docker build -t ink-reader .
docker run --rm -p 8080:8080 ink-reader
```

Or with Python, from the repo root:

```
pip install -r requirements.txt
python -m uvicorn ink_reader.app:app --port 8080
```

Open http://127.0.0.1:8080 and draw.

To train the model again, put the 4 MNIST `.gz` files in `data/mnist/` and run `python -m ink_reader.reader`.

## Deploy

Runs on Google Cloud Run. Every push to `main` rebuilds the Docker image and deploys it.