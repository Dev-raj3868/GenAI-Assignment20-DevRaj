# Movie Recommendation System — GenAI Assignment

A content-based movie recommendation app built with Streamlit. It cleans movie overview text, transforms it with TF-IDF and ranks similar movies using cosine similarity.

## Features / project scope

Loads a movie dataset from CSV; preprocesses overview text; builds unigram/bigram TF-IDF features; calculates cosine similarity; provides a Streamlit selector and returns similar movie titles. Recommendations are based on description similarity, not user ratings or collaborative filtering.

## Technology stack

Python, Streamlit, pandas, scikit-learn.

## Getting started

### Prerequisites

- Python 3.9 or later
- pip
- Git

### Clone and install

```bash
git clone https://github.com/Dev-raj3868/GenAI-Assignment20-DevRaj.git
cd GenAI-Assignment20-DevRaj
python -m venv .venv
# Activate the virtual environment, then:
pip install -r requirements.txt
```

### Run locally

```bash
streamlit run app.py
```

For JavaScript projects, check the package manifest for the exact available scripts. For Python projects, keep the dataset files in the expected project-relative locations.

## Data, configuration and security

- Do not commit private credentials, access tokens or API keys.
- Confirm dataset provenance, field definitions and usage rights before redistributing data.
- For model-based recommendations, document the algorithm and known limitations; do not claim accuracy that has not been evaluated.
- Replace placeholder content with accurate current programme details before publishing a training site.

## License

All rights are reserved. See [LICENSE](./LICENSE) for viewing and evaluation restrictions.

## Author

**Dev Raj** · [GitHub](https://github.com/Dev-raj3868)
