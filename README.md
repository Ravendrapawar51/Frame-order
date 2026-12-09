# Frame order

Build and run from this directory:

```sh
docker build -t frame-order .
docker run --rm --network none -v /path/to/video/:/frames:ro frame-order
```

The program prints one PNG filename per line. To run the focused tests locally,
install `requirements.txt` and run `python -m unittest`.
