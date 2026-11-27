import uvicorn
from dotenv import load_dotenv
load_dotenv()
uvicorn.run('monitoring.service:app', host='127.0.0.1', port=8000, workers=1)
