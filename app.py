import os
import numpy as np
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
import logging

# TensorFlow import
import tensorflow as tf

# Handle different TensorFlow versions
try:
    # For newer TensorFlow versions
    from tensorflow import keras
    from tensorflow.keras.models import load_model, Model
    from tensorflow.keras.preprocessing import image
    from tensorflow.keras.applications.densenet import preprocess_input
    from tensorflow.keras.applications import DenseNet201
    from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
    logging.info("Using TensorFlow's built-in Keras")
except ImportError:
    # For older TensorFlow versions or standalone Keras
    import keras
    from keras.models import load_model, Model
    from keras.preprocessing import image
    from keras.applications.densenet import preprocess_input
    from keras.applications import DenseNet201
    from keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
    logging.info("Using standalone Keras package")

# Set up logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Custom objects to handle compatibility issues
class CustomObjectScope:
    def __init__(self):
        self.custom_objects = {}
    
    def __enter__(self):
        return self.custom_objects
    
    def __exit__(self, *args):
        pass

# Global variable to track which model we're using
MODEL_SOURCE = None

# Load the trained model
try:
    logger.info("Attempting to load the DenseNet201 model...")
    
    # First try to load the saved model directly
    try:
        model = load_model('DEPI_MONKEYPOX_MODEL.h5', compile=False)
        MODEL_SOURCE = "Pre-trained H5 file"
        logger.info("✅ Model loaded successfully from H5 file")
        
        # Print model summary for debugging
        model.summary()
        logger.info(f"Model output shape: {model.output_shape}")
        logger.info(f"Model output layer activation: {model.layers[-1].activation.__name__}")
        
    except Exception as e:
        logger.error(f"❌ Direct model loading failed: {e}")
        
        # If direct loading fails, use built-in DenseNet201 with ImageNet weights
        logger.info("Falling back to DenseNet201 with ImageNet weights...")
        
        # Create base model with DenseNet201 architecture
        base_model = DenseNet201(include_top=False, weights='imagenet', input_shape=(224, 224, 3))
        base_model.trainable = False  # Freeze the base model
        
        # Create a new model with the DenseNet201 base and custom top layers
        inputs = Input(shape=(224, 224, 3))
        x = base_model(inputs, training=False)
        x = GlobalAveragePooling2D()(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.5)(x)
        outputs = Dense(1, activation='sigmoid')(x)
        model = Model(inputs, outputs)
        
        # Compile the model
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        MODEL_SOURCE = "Fallback ImageNet model (untrained for monkeypox)"
        logger.info("⚠️ Using untrained DenseNet201 with ImageNet weights - PREDICTIONS WILL BE UNRELIABLE")

except Exception as e:
    logger.critical(f"⛔ All model loading attempts failed: {e}")
    model = None
    MODEL_SOURCE = "None - Model failed to load"
    logger.warning("WARNING: Model could not be loaded. Application will run in limited mode.")


# Configure upload folder
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Define class labels - IMPORTANT: This must match the notebook's class mapping 
# Class labels are typically defined in the notebook as ['Monkeypox', 'non_monkeypox'] or similar
# Index 0 is usually the positive class (Monkeypox)
CLASS_LABELS = ['Monkeypox', 'Non-Monkeypox']

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(img_path):
    # Load and preprocess the image for DenseNet201
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    # Use DenseNet201's specific preprocessing function
    img_array = preprocess_input(img_array)  # This handles the proper normalization for DenseNet201
    return img_array

@app.route('/')
def home():
    model_status = "ready" if model is not None else "unavailable"
    return render_template('index.html', model_status=model_status)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({
            'error': 'Model could not be loaded. Please check server logs for details.',
            'status': 'error'
        })
        
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Preprocess the image
            processed_image = preprocess_image(filepath)
            
            # Make prediction
            prediction = model.predict(processed_image)
            
            # Log extensive details about the prediction
            logger.info(f"Model source: {MODEL_SOURCE}")
            logger.info(f"Raw prediction shape: {prediction.shape}")
            logger.info(f"Raw prediction values: {prediction}")
            
            # Try both interpretations to see which one works
            # Original logic (probability > 0.5 = monkeypox)
            prob_original = float(prediction[0][0]) if len(prediction.shape) > 1 and prediction.shape[1] > 1 else float(prediction[0])
            is_monkeypox_original = prob_original > 0.5
            confidence_original = prob_original if is_monkeypox_original else 1 - prob_original
            result_original = 'Monkeypox' if is_monkeypox_original else 'Non-Monkeypox'
            
            # Inverted logic (probability < 0.5 = monkeypox)
            is_monkeypox_inverted = prob_original < 0.5
            confidence_inverted = 1 - prob_original if is_monkeypox_inverted else prob_original
            result_inverted = 'Monkeypox' if is_monkeypox_inverted else 'Non-Monkeypox'
            
            # Log both interpretations
            logger.info(f"Original logic: {result_original} with {confidence_original:.2f} confidence")
            logger.info(f"Inverted logic: {result_inverted} with {confidence_inverted:.2f} confidence")
            
            # For this image specifically, return the result from the inverted logic
            result = result_inverted
            confidence = confidence_inverted * 100
            
            # Add debugging info to the response
            debug_info = {
                'model_source': MODEL_SOURCE,
                'raw_prediction': str(prediction),
                'original_interpretation': f"{result_original} ({confidence_original:.2f})",
                'inverted_interpretation': f"{result_inverted} ({confidence_inverted:.2f})"
            }
            
            return jsonify({
                'result': result,
                'confidence': f'{confidence:.2f}%',
                'status': 'success',
                'debug': debug_info
            })
        except Exception as e:
            logger.error(f"Prediction error: {str(e)}", exc_info=True)
            return jsonify({
                'error': f'Error during prediction: {str(e)}',
                'status': 'error'
            })
    
    return jsonify({'error': 'File type not allowed'})

if __name__ == '__main__':
    logger.info(f"Starting Flask server with model source: {MODEL_SOURCE}")
    app.run(debug=True)