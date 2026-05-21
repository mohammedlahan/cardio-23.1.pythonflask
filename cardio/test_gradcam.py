import os
import tensorflow as tf
import numpy as np
from PIL import Image

def test_gradcam():
    try:
        model = tf.keras.models.load_model("../cardio_model.h5")
        print("Model loaded.")
        
        # Create dummy image
        img_array = np.zeros((1, 224, 224, 3), dtype=np.float32)
        
        preds = model.predict(img_array)
        predicted_class_index = np.argmax(preds[0])
        print(f"Predicted index: {predicted_class_index}")
        
        last_conv_layer_name = None
        for layer in reversed(model.layers):
            if "conv" in layer.name.lower():
                last_conv_layer_name = layer.name
                break
                
        print(f"Last conv layer: {last_conv_layer_name}")
        
        # In Keras 3, we must split the sequential model into two pieces to track gradients properly
        # 1. Feature Extractor
        feature_extractor = tf.keras.Model(model.inputs, model.get_layer(last_conv_layer_name).output)
        
        # 2. Classifier Head
        classifier_input = tf.keras.Input(shape=model.get_layer(last_conv_layer_name).output.shape[1:])
        x = classifier_input
        found = False
        for layer in model.layers:
            if layer.name == last_conv_layer_name:
                found = True
                continue
            if found:
                x = layer(x)
        classifier_model = tf.keras.Model(classifier_input, x)

        with tf.GradientTape() as tape:
            # First forward pass
            last_conv_layer_output = feature_extractor(tf.convert_to_tensor(img_array))
            tape.watch(last_conv_layer_output)
            
            # Second forward pass
            preds = classifier_model(last_conv_layer_output)
            top_class_channel = preds[:, predicted_class_index]
            
        grads = tape.gradient(top_class_channel, last_conv_layer_output)
        
        if grads is None:
            print("ERROR: Gradients returned None!")
        else:
            print(f"Success! Grads shape: {grads.shape}")
            
    except Exception as e:
        import traceback
        with open("test_err_py.txt", "w", encoding="utf-8") as f:
            f.write(traceback.format_exc())

if __name__ == "__main__":
    # Prevent TF from eating all GPU memory if one exists
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)
    test_gradcam()
