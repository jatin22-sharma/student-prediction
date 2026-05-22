# Advanced ML Project using FastAPI + Streamlit

## Files
- `backend.py` → FastAPI backend with multiple GET and POST APIs
- `frontend.py` → Streamlit frontend
- `requirements.txt` → All required libraries

## Install libraries
```bash
pip install -r requirements.txt
```

## Run backend
```bash
uvicorn backend:app --reload
```

## Open API docs
```text
http://127.0.0.1:8000/docs
```

## Run frontend
Open another terminal and run:
```bash
streamlit run frontend.py
```

## APIs Used
### GET APIs
- `/`
- `/health`
- `/model-info`
- `/sample-input`
- `/history`
- `/feedback`

### POST APIs
- `/train`
- `/predict`
- `/batch-predict`
- `/feedback`
