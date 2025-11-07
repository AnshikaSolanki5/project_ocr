import cv2
import os
import shutil
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.applications.resnet50 import preprocess_input
import pickle
from PIL import Image

IMAGE_HEIGHT = 64
IMAGE_WIDTH = 64
max_seq_length = 1

model = load_model("savedModels/complete_model.h5")
with open('savedModels/tokenizer.pkl', 'rb') as handle:
    tokenizer = pickle.load(handle)

def preprocess_single_image(image_path):
    try:
        img = Image.open(image_path).convert('RGB')
        img = img.resize((IMAGE_WIDTH, IMAGE_HEIGHT))
        img_array = np.array(img)
        img_array = preprocess_input(img_array)
        return np.expand_dims(img_array, axis=0)
    except Exception as e:
        print(f"Error processing image: {e}")
        return None

def predict_on_image(image_path, text_input):
    processed_image = preprocess_single_image(image_path)
    if processed_image is None:
        print("Image processing failed.")
        return

    text_sequence = tokenizer.texts_to_sequences([text_input])
    padded_text_sequence = pad_sequences(text_sequence, maxlen=max_seq_length, padding='post')

    prediction_prob = model.predict([processed_image, padded_text_sequence])
    predicted_label_index = np.argmax(prediction_prob, axis=1)[0]

    word_index_to_token = {v: k for k, v in tokenizer.word_index.items()}
    predicted_word = word_index_to_token.get(predicted_label_index, "<Unknown>")

    print(text_input)
    word_image = cv2.imread(image_path)
    plt.imshow(cv2.cvtColor(word_image, cv2.COLOR_BGR2RGB))
    plt.show()
    print(f"Predicted Word: {predicted_word}")
    print("\n\n")

    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from PIL import Image
    import matplotlib.pyplot as plt
    import os

    # Load TrOCR model and processor
    processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten')
    model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten')

    # List of image paths (update with your actual image names)
    image_paths = [
        os.path.join(segmented_line, filename)
        for filename in os.listdir(segmented_line)
        if filename.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]

    # Loop through each image
    for idx, image_path in enumerate(image_paths, start=1):
        if not os.path.exists(image_path):
            print(f"[!] Image not found: {image_path}")
            continue

        # Load and resize image
        image = Image.open(image_path).convert("RGB")
        image_resized = image.resize((1000, int(1000 * image.height / image.width)))

        # Prepare image for the model
        pixel_values = processor(images=image_resized, return_tensors="pt").pixel_values

        # Generate prediction
        generated_ids = model.generate(pixel_values)
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        # Display image and text
        plt.figure(figsize=(6, 6))
        plt.imshow(image)
        plt.axis('off')
        plt.title(f"Image {idx} - Predicted Text:{generated_text}", fontsize=12)
        plt.tight_layout()
        plt.show()


# Image Segmentation

# Upload and read image
image_path = "prescriptions/cropped.PNG"
image = cv2.imread(image_path)
plt.imshow(image)
plt.show()

# Grayscale and noise reduction
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
plt.imshow(gray, cmap='gray')
plt.show()

# Adaptive thresholding
thresh = cv2.adaptiveThreshold(
    gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 3, 20
)
plt.imshow(thresh)
plt.show()

# Dilation with a more refined kernel
kernel = np.ones((1,30), np.uint8)
img_dilation = cv2.dilate(thresh, kernel, iterations=1)
plt.imshow(img_dilation)
plt.show()

# Contour detection and filtering by size
ctrs, _ = cv2.findContours(img_dilation, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
sorted_ctrs = sorted(ctrs, key=lambda ctr: (cv2.boundingRect(ctr)[1], cv2.boundingRect(ctr)[0]))

# Create output directory to store each segmented line image
output_dir = "segmented_lines"
os.makedirs(output_dir, exist_ok=True)

# Draw bounding boxes and display ROIs
for i, ctr in enumerate(sorted_ctrs):
    x, y, w, h = cv2.boundingRect(ctr)
    if w >= 10 and h >= 10:  # Filter small contours
        roi = image[y:y+h, x:x+w]
        plt.imshow(roi)
        plt.show()

        # Save the image
        output_path = f"{output_dir}/medicine_{i+1}.png"
        cv2.imwrite(output_path, cv2.cvtColor(roi, cv2.COLOR_RGB2BGR))  # Convert to BGR for saving
        print(f"Saved: {output_path}")

        # cv2.rectangle(image, (x, y), (x + w, y + h), (90, 0, 255), 2)

plt.imshow(image)
plt.show()

# Create output directory to store each segmented line image
word_dir = "Segmented_Words"
os.makedirs(word_dir, exist_ok=True)
word_cnt = 0

# Preprocess image for word segmentation with stricter filters to reduce letter segmentation
def preprocess_image_for_words(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    # Adjust the dilation to capture words, not individual letters
    thresh = cv2.adaptiveThreshold(
      gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 3, 20
    )
    kernel = np.ones((10, 3), np.uint8)  # Larger kernel for better word grouping
    dilated = cv2.dilate(thresh, kernel, iterations=2)

    return dilated

# Word Segmentation: Split handwritten part into words using bounding boxes
def segment_words(handwritten_part):
    processed_image = preprocess_image_for_words(handwritten_part)
    contours, _ = cv2.findContours(processed_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # sorted_contours = sorted(contours, key=lambda ctr: (cv2.boundingRect(ctr)[1], cv2.boundingRect(ctr)[0]))

    word_boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        # Fine-tuned filter: Enforcing stricter size conditions to capture words, not letters
        if w > 40 and h > 30 and w < 300 and h < 100:  # Adjust for whole words
            word_boxes.append((x, y, w, h))

    word_boxes = sorted(word_boxes, key=lambda box: box[0])  # Sort by x-coordinate

    # Visualize word bounding boxes
    word_image = handwritten_part.copy()
    for (wx, wy, ww, wh) in word_boxes:
        word_roi = handwritten_part[wy:wy+wh, wx:wx+ww]

        # Save each handwritten word as a separate image
        global word_cnt
        word_cnt = word_cnt + 1;
        output_path = f"{word_dir}/word_{word_cnt+1}.png"
        cv2.imwrite(output_path, word_roi)
        print(f"Saved: {output_path}")
        cv2.rectangle(word_image, (wx, wy), (wx + ww, wy + wh), (0, 255, 0), 2)

    plt.figure(figsize=(5, 5))
    plt.imshow(cv2.cvtColor(word_image, cv2.COLOR_BGR2RGB))
    plt.title("Word Bounding Boxes")
    plt.axis('off')
    plt.show()

    return word_boxes

word_boxes = []

# Step 2: Word segmentation - Split the handwritten part into words using bounding boxes
for segm_line in os.listdir(output_dir):
  print(segm_line)
  line_image = cv2.imread(os.path.join(output_dir, segm_line))
  plt.imshow(cv2.cvtColor(line_image, cv2.COLOR_BGR2RGB))
  plt.show()
  boxes = segment_words(line_image)
  word_boxes.extend(boxes)

cnt = 0
for segm_word in os.listdir(word_dir):
  cnt = cnt + 1
  print(segm_word)
  word_image = cv2.imread(os.path.join(word_dir, segm_word))
  plt.imshow(cv2.cvtColor(word_image, cv2.COLOR_BGR2RGB))
  plt.show()
print(cnt)

# Predict
print("Example transcription input")
for segm_word in os.listdir(word_dir):
    img_path = os.path.join(word_dir, segm_word)
    text_input = "Example medicine : "
    predict_on_image(img_path, text_input)


# Function to clean a directory
def clean_directory(directory):
    if os.path.exists(directory):
        shutil.rmtree(directory)  # Remove the directory and all its contents
        print(f"Cleaned: {directory}")
    os.makedirs(directory, exist_ok=True)  # Recreate the empty directory

clean_directory(output_dir)
clean_directory(word_dir)