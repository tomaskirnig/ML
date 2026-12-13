# Machine Learning · Written Exam (Code `3GXBK`)

Source: 4 photos in `priprava_zk/` (`PXL_20261209_114051931.jpg`, `PXL_20261209_114053596.MACRO_FOCUS.jpg`, `PXL_20261209_120332468.jpg`, `PXL_20261209_120353940.jpg`).

## Format & Scoring

- **Total**: 8 questions, **100 pts** (Q1: 10, Q2: 24, Q3: 10, Q4: 12, Q5: 10, Q6: 12, Q7: 12, Q8: 10)
- **Question types listed in instructions**:
  1. **Single choice** — circle one letter (A–D)
  2. **Matching** — write letter(s) in boxes; some options are not used (not present in this variant, but in header instructions)
  3. **True/False** — circle `TRUE` or `FALSE`, then justify below
  4. **Open / Short answer** — intuitive explanation on dotted lines

> **Note**: Lecture slides also include `ml_10` (Time Series Analysis) and `ml_11` (Graph Neural Networks), which did not appear in this specific 8-question exam variant.

---

## Transcribed Questions & Answer Keys

### Q1 — DNN Basics & Optimization (10 pts · Single choice)
**Which statement best describes mini-batch gradient descent?**
- A: Weights are updated after every single training sample, so each update uses exactly one example...
- **B (Correct)**: Weights are updated after each small subset of samples (e.g., 32–64), balancing gradient stability...
- C: Weights are updated once per epoch, after computing the gradient over the entire training set.
- D: Weights are updated only when the validation loss increases, using all samples seen since the...

### Q2 — CNNs & Vision Transformers (24 pts · Open)
**Stacking many plain convolutional layers often makes performance worse. Explain intuitively how [a residual] block $y = F(x) + x$ helps in:**
1. **the forward pass**
2. **the backward pass**

**Key answer**:
1. **Forward pass**: Skip connection preserves input features $x$; learning identity mapping is trivial ($F(x) \to 0$), so deeper layers do not degrade accuracy below shallower ones.
2. **Backward pass**: Gradient $\frac{\partial y}{\partial x} = \frac{\partial F(x)}{\partial x} + I$ creates a direct gradient highway back to early layers, preventing vanishing gradients.

### Q3 — Autoencoders, VAE & U-Net (10 pts · Single choice)
**Why does a VAE use the reparameterization trick $z = \mu + \sigma \odot \epsilon,\ \epsilon \sim \mathcal{N}(0, 1)$?**
- A: It rescales every latent vector to unit length, so that the KL divergence term becomes e...
- **B (Correct)**: Sampling $z$ directly from $\mathcal{N}(\mu, \sigma^2)$ is not differentiable; moving the randomness into $\epsilon$ lets [gradients flow through $\mu$ and $\sigma$].
- C: It replaces the continuous latent space with a discrete codebook, so each input is ma[pped to a discrete] vector.
- D: It removes all randomness from the VAE, so the encoder always outputs the same lat[ent vector].

### Q4 — Recurrent Networks (12 pts · True/False + justify)
**A bidirectional RNN is a good choice for live speech transcription where every word must be shown immediately as it is spoken, because it uses both past and future context and is therefore more accurate.**

- **Answer**: **FALSE**
- **Justification**: A bidirectional RNN processes the sequence both forward and backward, requiring future inputs (words not yet spoken). In live zero-latency streaming transcription, future context is unavailable.

### Q5 — NLP & Word Embeddings (10 pts · Single choice)
**What is the difference between the Skip-Gram and CBOW variants of Word2Vec?**
- A: Skip-Gram produces a different vector for every occurrence of a word, whereas CBOW produces one vector per word.
- B: Skip-Gram is trained only on single characters, whereas CBOW is trained on whole sentences treated as single tokens.
- **C (Correct)**: Skip-Gram predicts the surrounding context words from the center word, whereas CBOW predicts the center word from its context.
- D: Skip-Gram predicts the center word from its surrounding context words, whereas CBOW predicts the context from the center word.

### Q6 — Transformers & BERT (12 pts · Open)
**Why must positional encodings be added to the token embeddings of a Transformer? What would happen to the sentences *"Dog bites man"* and *"Man bites dog"* in a Transformer encoder without them?**

**Key answer**:
- Self-attention is permutation-equivariant (no built-in notion of token order/position), so positional encodings inject sequence order into token representations.
- Without positional encodings, *"Dog bites man"* and *"Man bites dog"* contain the exact same multiset (bag) of token embeddings and yield identical/permuted representations — the encoder cannot distinguish subject from object (who bit whom).

### Q7 — Object Detection (12 pts · Single choice)
**How do anchor-free detectors (e.g., YOLOv8 and later) predict bounding boxes?**
- A: The model detects only objects with a fixed 1:1 aspect ratio, which removes the need to tune anchor shapes.
- B: The model no longer predicts box coordinates at all and outputs only a class label for each grid cell.
- **C (Correct)**: Each grid point directly predicts its distances to the four box edges, so no predefined anchor shapes are needed.
- D: Each grid cell predicts offsets relative to predefined anchor templates, whose sizes come from k-means on training boxes.

### Q8 — Generative Models (10 pts · Single choice)
**How do latent diffusion models make high-resolution generation computationally feasible?**
- A: They generate a small 64×64 image in pixel space and then enlarge it using simple bilinear interpolation.
- B: They reduce the number of training images by learning only from text embeddings instead of real pictures.
- **C (Correct)**: They run the denoising in the compressed latent space of an autoencoder and decode to pixels once at the end.
- D: They replace the iterative denoising with a single forward pass of a GAN generator in pixel space.
