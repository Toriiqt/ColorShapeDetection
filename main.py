
import cv2
import numpy as np

# ==========================================
# 1. PROJECT SETTINGS
# ==========================================

IMAGE_PATH = "my_test_image.jpg"
OUTPUT_PATH = "detected_output.png"

# Ignore very small areas to reduce noise.
MIN_AREA = 300

# ==========================================
# 2. COLOR RANGES (HSV)
# ==========================================

COLOR_RANGES = {
    "Red": [
        (np.array([0, 100, 80]), np.array([10, 255, 255])),
        (np.array([170, 100, 80]), np.array([180, 255, 255]))
    ],

    "Orange": [
        (np.array([11, 100, 80]), np.array([22, 255, 255]))
    ],

    "Yellow": [
        (np.array([23, 100, 80]), np.array([35, 255, 255]))
    ],

    "Green": [
        (np.array([36, 60, 50]), np.array([85, 255, 255]))
    ],

    "Blue": [
        (np.array([90, 60, 50]), np.array([135, 255, 255]))
    ]
}


# ==========================================
# 3. SHAPE CLASSIFICATION
# ==========================================

def classify_shape(contour):

    perimeter = cv2.arcLength(contour, True)

    if perimeter == 0:
        return "Unknown"

    approx = cv2.approxPolyDP(
        contour,
        0.025 * perimeter,
        True
    )

    corners = len(approx)

    area = cv2.contourArea(contour)

    if area == 0:
        return "Unknown"

    # Check how close the object is to a circle.
    circularity = (4 * np.pi * area) / (perimeter ** 2)

    if circularity >= 0.82 and corners >= 6:
        return "Circle"

    if corners == 3:
        return "Triangle"

    elif corners == 4:

        # Check the object's rotated dimensions.
        rect = cv2.minAreaRect(contour)

        width, height = rect[1]

        if width == 0 or height == 0:
            return "Unknown"

        ratio = max(width, height) / min(width, height)

        if ratio <= 1.15:
            return "Square"

        return "Rectangle"

    elif corners == 5:
        return "Pentagon"

    elif corners >= 6:
        return "Circle"

    return "Unknown"


# ==========================================
# 4. CHECK LABEL POSITION
# ==========================================

def labels_overlap(new_box, old_boxes):

    x1, y1, x2, y2 = new_box

    for old in old_boxes:

        ox1, oy1, ox2, oy2 = old

        if not (
            x2 <= ox1 or
            x1 >= ox2 or
            y2 <= oy1 or
            y1 >= oy2
        ):
            return True

    return False


# ==========================================
# 5. DRAW CLEAR OBJECT LABELS
# ==========================================

def draw_label(image, label, x, y, w, h, used_labels):

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48
    thickness = 1

    (text_w, text_h), baseline = cv2.getTextSize(
        label, font, font_scale, thickness
    )

    image_h, image_w = image.shape[:2]

    padding = 5

    label_w = text_w + padding * 2
    label_h = text_h + baseline + padding * 2

    # Try placing the label above or below the object.
    positions = [
        (x, y - label_h - 3),
        (x, y + h + 3),
        (x, y + 3),
        (x + w - label_w, y - label_h - 3)
    ]

    selected_position = None

    for lx, ly in positions:

        lx = max(0, min(lx, image_w - label_w))
        ly = max(0, min(ly, image_h - label_h))

        candidate = (
            lx,
            ly,
            lx + label_w,
            ly + label_h
        )

        if not labels_overlap(candidate, used_labels):

            selected_position = (lx, ly)
            used_labels.append(candidate)
            break

    # Use the object's upper-left corner if no position is free.
    if selected_position is None:

        lx = max(0, min(x, image_w - label_w))
        ly = max(0, min(y, image_h - label_h))

        selected_position = (lx, ly)

    lx, ly = selected_position

    # Draw a dark background.
    cv2.rectangle(
        image,
        (lx, ly),
        (lx + label_w, ly + label_h),
        (0, 0, 0),
        -1
    )

    # Draw white text.
    cv2.putText(
        image,
        label,
        (lx + padding, ly + text_h + padding),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )



# ==========================================
# 6. DETECT COLORS AND SHAPES
# ==========================================

def detect_colors_and_shapes(image):

    output = image.copy()

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    # Create a small kernel for noise removal.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    total_objects = 0
    used_labels = []

    print("\n===== DETECTION RESULTS =====")

    for color_name, ranges in COLOR_RANGES.items():

        # Create a mask for the selected color.
        mask = np.zeros(
            hsv.shape[:2],
            dtype=np.uint8
        )

        for lower, upper in ranges:

            color_mask = cv2.inRange(
                hsv,
                lower,
                upper
            )

            mask = cv2.bitwise_or(
                mask,
                color_mask
            )

        # Remove small noise.
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )

        # Fill small gaps in objects.
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        # Find object boundaries.
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:

            area = cv2.contourArea(contour)

            # Ignore very small objects.
            if area < MIN_AREA:
                continue

            shape_name = classify_shape(contour)

            if shape_name == "Unknown":
                continue

            # Get the bounding box.
            x, y, w, h = cv2.boundingRect(contour)

            # Draw the bounding box.
            cv2.rectangle(
                output,
                (x, y),
                (x + w, y + h),
                (0, 0, 0),
                2
            )

            # Prepare the object label.
            label = f"{color_name} {shape_name}"

            draw_label(
                output,
                label,
                x, y, w, h,
                used_labels
            )

            total_objects += 1

            print(f"Detected: {label}")

    print("\nTotal objects detected:", total_objects)

    # Display total count at the bottom of the image.
    height, width = output.shape[:2]

    cv2.rectangle(
        output,
        (0, height - 45),
        (width, height),
        (255, 255, 255),
        -1
    )

    cv2.putText(
        output,
        f"Total Objects: {total_objects}",
        (15, height - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2,
        cv2.LINE_AA
    )

    # Return the processed image and total count.
    return output, total_objects


# ==========================================
# 7. DISPLAY IMAGE
# ==========================================

def display_image(window_name, image):

    max_width = 1100
    max_height = 750

    height, width = image.shape[:2]

    scale = min(
        max_width / width,
        max_height / height,
        1.0
    )

    if scale < 1.0:

        new_width = int(width * scale)
        new_height = int(height * scale)

        image = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

    cv2.imshow(window_name, image)


# ==========================================
# 8. MAIN PROGRAM
# ==========================================

def main():

    # Load the input image.
    image = cv2.imread(IMAGE_PATH)

    if image is None:

        print("ERROR: Image could not be loaded.")
        print("Check the image filename and folder.")

        return

    print("Input image loaded successfully.")

    # Detect colors and shapes.
    output, total_objects = detect_colors_and_shapes(image)

    # Save the result.
    success = cv2.imwrite(
        OUTPUT_PATH,
        output
    )

    if success:
        print("Output saved as:", OUTPUT_PATH)
    else:
        print("ERROR: Could not save output image.")

    # Display original and detected images.
    display_image("Original Image", image)

    display_image("Color and Shape Detection", output)

    print("\nPress any key on an image window to exit.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


# Start the program.
if __name__ == "__main__":
    main()
