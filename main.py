import io
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from NeuralNetwork import NeuralNetwork
from pydantic import BaseModel
import numpy as np
from fastapi.middleware.cors import CORSMiddleware


nn = NeuralNetwork()

nn.load("model.npz")
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
@app.get("/")
async def home():

    return {"message": "ok"}
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    
    image = Image.open(io.BytesIO(image_bytes))
    
    #  check the image transparency
    if image.mode in ('RGBA', 'LA') or (image.mode == 'P' and 'transparency' in image.info):
        background = Image.new('RGBA', image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, image.convert('RGBA'))
        
    image = image.convert('L')
    
    image = image.resize((28, 28))
    
    input_data = np.array(image).reshape(784, 1)
    input_data = 255 - input_data

    # --- debug saving the image ---
    # debug_image = Image.fromarray(input_data.reshape(28, 28).astype(np.uint8))
    # debug_image.save("DEBUG_WHAT_NETWORK_SEES.png")
    # -----------------------------------

    # normalize the image
    if input_data.max() > 1.0:
        input_data = input_data / 255.0
        
    #magic predict
    output = nn.predict(input_data)
    predicted_digit = int(output[0])
    
    return {
        "filename": file.filename,
        "prediction": predicted_digit
    }