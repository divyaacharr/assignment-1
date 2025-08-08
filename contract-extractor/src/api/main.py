from fastapi import FastAPI, UploadFile, File
from src.api.utils import handle_file

app = FastAPI(title="Rental Agreement Metadata API")

@app.get("/")
async def root():
    return {"message": "Server is working!"}

@app.get("/test")
async def test():
    return {"status": "OK", "message": "Test endpoint works"}

@app.post("/extract")
async def extract(file: UploadFile = File(...)):
    content = await file.read()
    result = handle_file(content, file.filename)  # This calls your utils.py function
    return result
