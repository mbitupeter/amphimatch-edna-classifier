# AmphiMatch

Streamlit app that classifies environmental 16S amplicon reads from an uploaded FASTQ file as western toad, wood frog, or Columbia spotted frog. It uses a saved logistic regression model on orientation-invariant 6-mer frequencies. Low-confidence or off-length reads are filtered before the file-level result is shown.

Raw FASTQ/FASTA files, labelled sequence tables, and other lab data are not in this repository.

## Run locally

Python 3.12 or 3.13:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then upload a FASTQ file in the browser. The saved model is `models/amphimatch_best.joblib`.

## Streamlit Community Cloud

Use this repository, set the main file path to `app.py`, and deploy. Keep the repo private if you want the source limited to people you invite; the public app link will still work once it is deployed.
