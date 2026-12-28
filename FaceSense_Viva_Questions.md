# FaceSense: Viva Question Bank

### Category 1: The Pipeline & Architecture
**1. Walk me through the exact pipeline.**
**A:** The frontend captures a downscaled frame, converts it to Base64, and POSTs it. The backend decodes it, runs FIQA quality checks (like brightness and blur), applies low-light enhancement if needed, detects the face using SSD, and finally extracts the ArcFace embedding for comparison.

**2. Why send Base64 images over HTTP instead of streaming video?**
**A:** Streaming raw video requires complex WebSockets or WebRTC. By capturing frames on the HTML canvas and sending compressed Base64 JPEGs via HTTP POST, we cut payload size by 40% and keep the architecture totally dependency-free.

**3. What does "warming up" the model mean?**
**A:** TensorFlow takes several seconds to allocate memory and build its execution graph on the very first run. We pass a dummy image through the pipeline during server boot-up so the model is already in RAM, making the user's first scan instant.

**4. How does the system remember faces without a heavy SQL database?**
**A:** When a user registers, we extract their 512-D ArcFace vector and cache it locally in a lightweight `.pkl` (Pickle) file. During a live scan, comparing vectors in RAM takes less than a millisecond.

### Category 2: Convolutional Neural Networks (CNNs)
**5. Why use a CNN instead of a standard flattened neural network?**
**A:** Flattening an image destroys spatial relationships (like knowing an eye is next to a nose). CNNs use sliding filters that preserve this spatial structure and drastically reduce the number of parameters needed.

**6. What is a 'Kernel' or 'Filter' in a CNN?**
**A:** It is a small mathematical grid (e.g., 3x3) that slides across the image to detect features. Early layers detect basic edges, while deeper layers combine them to detect complex shapes like a jawline.

**7. What do 'Stride' and 'Padding' do?**
**A:** Stride is how many pixels the filter moves at a time; higher stride shrinks the output faster. Padding adds a border of zero-pixels around the image so the filter can accurately scan the very edges of the face.

**8. ArcFace uses a ResNet backbone. What makes ResNet special?**
**A:** ResNet introduced "Skip Connections" to solve the vanishing gradient problem. It allows data to bypass certain layers, enabling us to train incredibly deep networks without the training process dying.

**9. What is the 'Fully Connected Layer' at the end of the CNN?**
**A:** The convolutional layers extract facial features. The fully connected layer at the very end flattens those features into the final 1D array—in our case, the 512-dimensional embedding vector used for matching.

**10. How do you prevent a CNN from overfitting?**
**A:** We use techniques like Dropout (randomly turning off neurons during training) and Data Augmentation (randomly flipping or darkening training images) so the model learns robust features instead of memorizing perfect photos.

### Category 3: FaceSense Specifics & Biometrics
**11. Why use Cosine Similarity instead of Euclidean distance?**
**A:** ArcFace outputs normalized vectors (length of 1). Since the lengths are identical, the only difference between two faces is the angle between their vectors. Cosine Similarity directly measures that angle.

**12. Why did you change your detector from MTCNN to SSD?**
**A:** In dark rooms, digital noise confused MTCNN's sliding-window pyramid, causing massive 2-second lag spikes. SSD evaluates the entire frame in a single forward pass, making it immune to noise and dropping latency to ~50ms.

**13. Softmax loss vs. ArcFace loss?**
**A:** Softmax just wants the correct class to have the highest probability. ArcFace adds an "Angular Margin" that mathematically forces faces of the same person to cluster tightly together while pushing different identities far apart.

**14. Why does recognition fail if someone is 3 meters away?**
**A:** At 3 meters, a face is too few pixels wide. Since the CNN expects a 112x112 pixel crop, critical identity details physically don't exist in the data, making it impossible to extract an accurate embedding.

**15. Why not use AI Super-Resolution to upscale far-away faces?**
**A:** Generative AI is prone to hallucination. Guessing facial details can artificially alter a person's identity and cause False Accepts (security breaches). Prompting the user to "Move Closer" is mathematically safer.

### Category 4: Image Processing & FIQA
**16. What is FIQA?**
**A:** Face Image Quality Assessment. It mathematically checks if a frame is too dark or blurry before running heavy AI on it, saving CPU cycles and preventing false rejections.

**17. How do you detect motion blur?**
**A:** We calculate the Variance of the Laplacian, which measures the spread of sharp edges in the image. If the variance is very low, it proves the image lacks high-frequency details and is blurred.

**18. Why use Gamma correction for low-light frames?**
**A:** Gamma correction applies a non-linear curve that stretches out dark pixel values specifically. This reveals hidden facial features in the shadows without overexposing the already well-lit areas.

**19. What is CLAHE and why is it better than Histogram Equalization?**
**A:** CLAHE equalizes contrast in localized grids rather than the whole image, and it "clips" the histogram to prevent sensor noise from being artificially amplified, which ruins CNN embeddings.

**20. Why force a single-threaded Python architecture?**
**A:** Multi-threaded web servers cause TensorFlow to rebuild its execution graph for every new thread, creating 5-second lag spikes. Routing all requests through one "warmed up" main thread dropped latency to sub-0.5 seconds.
