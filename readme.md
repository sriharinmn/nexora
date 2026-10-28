# Vibe Matcher

Describe a style in plain words, like "energetic urban chic" or "cozy weekend comfort", and get the fashion products that match it best.

Vibe Matcher embeds every product (name, description and vibe tags) with the `all-MiniLM-L6-v2` sentence-transformer, embeds the query the same way, and ranks products by cosine similarity. It's a Streamlit app over a 15-product sample catalogue.

![Landing page](./landing-page.png)

## Results

From [`evaluation.ipynb`](./evaluation.ipynb), on the 15-product catalogue:

| Query | Top match | Cosine score |
|---|---|---:|
| energetic urban chic | Urban Streetwear Bomber | 0.54 |
| minimal professional look | Minimalist Silk Blouse | 0.51 |
| romantic evening elegance | Glamorous Sequin Top | 0.48 |
| cozy weekend comfort | Cozy Oversized Sweater | 0.44 |
| bold rebellious style | Edgy Leather Moto Jacket | 0.40 |
| beachy vacation mode | Sunset Beach Kaftan | 0.38 |

Each query takes about **12 ms** end to end on CPU: about 12 ms to embed the query, plus about 0.3 ms for the similarity search (`latency_benchmarks.csv`).

## Run it

```bash
git clone https://github.com/sriharinmn/vibe-matcher.git
cd vibe-matcher
pip install -r requirements.txt
streamlit run app.py
```

The sidebar sets how many results to show (1–5) and a minimum match score, and has example vibes to try.

## Layout

```
app.py                 Streamlit app
models/embedder.py     sentence-transformer wrapper
utils/data_loader.py   loads the catalogue and builds the text to embed
utils/similarity.py    cosine-similarity ranking with a score threshold
data/products.json     15-product sample catalogue
evaluation.ipynb       evaluation and latency benchmarks
```
