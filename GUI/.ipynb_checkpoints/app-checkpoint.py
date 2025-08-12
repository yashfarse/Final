from flask import Flask, render_template, request, redirect, url_for
import tensorflow as tf
import numpy as np
import cv2
import os

# Initialize Flask app
app = Flask(__name__)

# Path to save uploaded images
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the trained model
model_path = "my_model.h5"  # Replace with your model path
model = tf.keras.models.load_model(model_path)

# Define image preprocessing function
def preprocess_image(image_path, target_size=(224, 224)):
    img = cv2.imread(image_path)
    img = cv2.resize(img, target_size)  # Resize the image
    img = img.astype('float32') / 255.0  # Normalize the image
    img = np.expand_dims(img, axis=0)  # Add a batch dimension
    return img

# Define the home route
@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        # Check if an image file was uploaded
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        
        # Save the uploaded file
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(file_path)
        
        # Preprocess and predict
        processed_image = preprocess_image(file_path)
        prediction = model.predict(processed_image)
        predicted_bone_age = prediction[0][0]
        
        
        # Redirect to result page with prediction
        return render_template('result.html', file_path=file_path, prediction=predicted_bone_age)
    return render_template('index.html')

# Run the app
if __name__ == '__main__':
    app.run(debug=True)
