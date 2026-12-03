# AI Feedback Analyzer
A Streamlit workbench for categorizing text feedback, comparing batches and reviewing summaries. [The app](my_app.py) uses Groq for model calls and SQLite for local analysis history.
## Run and demonstrate
Create a Python virtual environment, run `python -m pip install -r requirements.txt`, set a local `GROQ_API_KEY` and run `streamlit run my_app.py`. Demonstrate with a fabricated comment or sample CSV. Use synthetic data for saved history and captures.
## Limits and next steps
Model suggestions should be reviewed before use. Add deterministic tests for parsing and storage, and review privacy and error handling before using real feedback.
