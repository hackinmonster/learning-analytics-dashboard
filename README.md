# Learning Analytics System

I built this project as an end-to-end learning analytics system that uses student interaction data from the [2011 Goldstein, Baker & Heffernan ASSISTments dataset](https://sites.google.com/site/assistmentsdata/datasets/2011-goldstein-baker-heffernan?authuser=0).


The system includes:

- A data ingestion pipeline that loads and preprocesses data with pandas, then validates it with pydantic schemas, and performs quality checks.

- Feature engineering mostly using pandas but also PySpark for sequence aggregations.

- Model training with Bayesian Knowledge Tracing (BKT) and P(J) for baseline. Both of them are trained on per skill or per student-skill combinations.

- Analysis modules for mastery trajectories, problem difficulty scores, engagement metrics. The difficulty analysis is looking at the "Goldilocks effect" of how well the problem difficulty matches student ability.

- A FastAPI service to expose mastery estimates and dfficulty scores with REST endpoints.

- A Streamlit dashboard to visualize mastery trends, difficulty matching, learnign gains.


## Project structure

- `src/data/` - Data loading and validation
- `src/features/` - Feature engineering
- `src/models/` - BKT and P(J) models
- `src/analysis/` - Mastery, difficulty, engagement
- `src/evaluation/` - Model evaluation metrics
- `src/api/` - FastAPI endpoints
- `src/dashboard/` - Streamlit dashboard
- `scripts/` - Pipeline and training scripts
- `data/` - Input data
- `output/` - Results and saved models


## How to run

Run the full pipeline:

```python scripts/run_pipeline.py```

Start the API:

```uvicorn src.api.main:app --port 8000```

Start the dashboard:

```streamlit run src/dashboard/app.py```


## Outputs

Running the pipeline produces:

- Mastery estimates over time

- Problem difficulty scores

- Basic engagement metrics

- Saved model files and CSV summaries

Background:

BKT is an algorithm for estimating student mastery over time. Mastery is latent, but we can estimate the probability of mastery when students answer questions. Just because a student answered correctly, it doesn't mean they know it (they could have guessed), and just because they answered incorrectly, it doesn't mean they don't know it (could have slipped). BKT considers that these can happen when it makes predictions. Out of the knowledge tracing algorithms out there, BKT is very commonly used because its simple, robust, and aligned with how learning unfolds in many learning technologies. For many knowledge components (KC), learning often looks more like a step than a smooth gradient. We can kind of interpret this as an 'aha' moment.  
