# resume-gap

Job postings use specific words and resumes often skip them. This lists the terms from a posting that your resume never mentions.

![resume-gap](docs/screenshot.jpg)

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

- Term matching is plain TF-IDF with a light stemmer, not a language model. It will miss synonyms.
- Only add a term to your resume if it is true.
