# Machine Learning (3GXBK) — Zkouškový tahák

**Formát zkoušky (z reálného testu `3GXBK`):** papír + tužka · **8 otázek / 100 b** · 4 typy otázek: **Single choice** (A–D), **Matching** (přiřazení písmen, některé možnosti zbydou), **True/False + zdůvodnění**, **Open** (intuitivní vysvětlení).

## Rychlá mapa (ADHD navigace)

| # | Téma (přednáška) | Zkouškový fokus | Odhad |
|---|---|---|---|
| 1 | [DNN Basics & Optimizers](#1-dnn-basics--optimizers-ml_01) (`ml_01`) | Perceptron, Backprop, L1/L2, Dropout, BatchNorm, AdamW | ~7 min |
| 2 | [Classification & Regression](#2-classification--regression-ml_02) (`ml_02`) | Aktivace + Loss matice, proč Cross-Entropy místo MSE | ~5 min |
| 3 | [CNNs & Vision Transformers](#3-cnns--vision-transformers-ml_03) (`ml_03`) | Receptive Field, 3×3 vs 5×5, 1×1, GAP, **ResNet**, ViT | ~8 min |
| 4 | [Autoencoders, VAE & U-Net](#4-autoencoders-vae--u-net-ml_04) (`ml_04`) | AE vs VAE, ELBO, **Reparameterization**, U-Net, LDM, MAE | ~8 min |
| 5 | [Recurrent Neural Networks](#5-recurrent-neural-networks-ml_05) (`ml_05`) | BPTT, Clipping, Teacher Forcing, **Bi-RNN**, LSTM vs GRU | ~7 min |
| 6 | [NLP & Word Embeddings](#6-nlp--word-embeddings-ml_06) (`ml_06`) | n-gram sparsity, **Skip-Gram vs CBOW**, GloVe, Pointer-Gen | ~6 min |
| 7 | [Transformers & BERT](#7-transformers--bert-ml_07) (`ml_07`) | Q/K/V, **Positional Encoding**, MHA, Causal Mask, **BERT** | ~8 min |
| 8 | [Object Detection](#8-object-detection-ml_08) (`ml_08`) | IoU/mAP, R-CNN→Mask (RoI Align), **YOLOv8 anchor-free**, DETR | ~8 min |
| 9 | [Generative Models](#9-generative-models-ml_09) (`ml_09`) | Trilemma, GAN/WGAN-GP, **DDPM/LDM/CFG**, Flow Matching, FID | ~8 min |
| 10 | [Time Series Analysis](#10-time-series-analysis-ml_10) (`ml_10`) | Min-lag, Stationarity, TCN RF, Pinball, PatchTST/iTransf/TFT, RevIN | ~8 min |
| 11 | [Graph Neural Networks](#11-graph-neural-networks-ml_11) (`ml_11`) | COO, Equivariance, **GCN**, GAT, GraphSAGE, GIN, **Over-Smoothing** | ~8 min |
| ★ | [Master Matching tahák](#-master-matching-tahák-5-min-před-zkouškou) | Rychlé párování Problém → Řešení | ~5 min |

---

## 1. DNN Basics & Optimizers (`ml_01`)

### Jádro (Intuice & klíčové pojmy)
- **Perceptron (Single-layer NN):** $y_i \in \{-1, +1\}$, výstup $z_i = \text{sign}(W \cdot X_i + b)$, update $W^{t+1} = W^t + \eta(y_i - z_i)X_i$. Umí naučit **jen lineární model**.
- **MLP & Backpropagation:** Skryté vrstvy přidávají nelinearitu (Sigmoid, Tanh, ReLU, Softmax). Skryté neurony **nemají přímý label**, proto se chyba šíří zpětně řetízkovým pravidlem (**chain rule**): $\frac{\partial E}{\partial w_i} = \frac{\partial E}{\partial y}\frac{\partial y}{\partial z}\frac{\partial z}{\partial w_i}$.
- **Batch vs. SGD vs. Mini-batch GD:** **Batch** (celý dataset — přesný gradient, extrémně drahý), **SGD** (1 vzorek — levné, chaotické oscilace), **Mini-batch** (malá podmnožina, např. 32–64 — kompromis stability gradientu a rychlosti).
- **Regularizace:** **L1 (Lasso)** $+\lambda\sum|\beta_j|$ (řídkost), **L2 (Ridge)** $+\lambda\sum\beta_j^2$ (malé váhy). **Dropout** během tréninku náhodně nuluje zlomek $p$ neuronů (proti **interdependent learning**); při testu jedou všechny aktivace zmenšené o faktor $p$.
- **Batch Normalization:** Řeší **Internal Covariate Shift** (posun distribucí aktivací v průběhu tréninku) standardizací výstupu vrstvy na batchi: $x' = \frac{x - \bar{x}}{\sqrt{\sigma^2 + \epsilon}}$.
- **Bias–Variance:** **High Bias → Underfitting** (model je moc slabý). 4 opravy ze slidů: (1) snížit regularizaci, (2) prodloužit trénink, (3) komplexnější features, (4) zvýšit komplexitu modelu. **High Variance → Overfitting** (učí se šum).

### Srovnání optimalizátorů (`ml_01`)
| Optimalizátor | Typ LR | Mechanismus / Vzorec | Hlavní výhoda | Hlavní nevýhoda |
|---|---|---|---|---|
| **SGD** | Fixed | $w - \eta \nabla L_i$ | Jednoduchý, rychlý krok | Chaotické oscilace |
| **Momentum** | Fixed | EWMA: $v_t = \beta v_{t-1} + \eta\nabla L$ | Tlumí oscilace, drží směr | Stále jeden globální LR |
| **Adagrad** | Adaptive | $G_t = \sum_{i=1}^t (\nabla L_i)^2$, dělí $\sqrt{G_t+\epsilon}$ | Skvělý pro **řídká (sparse) data** | LR monotónně klesá až k nule |
| **RMSprop** | Adaptive | EWMA čtverců $G_t = \beta G_{t-1} + (1-\beta)(\nabla L_t)^2$ | Opravuje mizící LR Adagradu | Citlivý na $\beta$ |
| **Adam** | Adaptive | 1. moment $m_t$ (Momentum) + 2. moment $v_t$ (RMSprop) | Výchozí volba pro DL | Vyšší výpočetní náročnost |
| **AdamW** | Adaptive | **Decoupled weight decay** ($+\lambda w_t$ mimo adaptivní škálování) | Lepší generalizace | Nutno ladit navíc $\lambda$ |

*(Další zmíněné adaptivní: **RAdam** stabilizuje start, **AdaBelief** rozdíl očekávaného vs reálného gradientu, **Lookahead** pomalá/rychlá váha, **Lion** znaménkový update.)*

### T/F chytáky
- ❌ *Perceptron dokáže vyřešit XOR / nelineárně separabilní data.* → **FALSE** (jen lineární hranice; nelinearita vyžaduje skrytou vrstvu).
- ❌ *V Adagradu může learning rate v pozdějších epochách znovu vzrůst.* → **FALSE** (suma čtverců $G_t$ jen roste, LR monotónně klesá).
- ❌ *High bias znamená overfitting.* → **FALSE** (High Bias = **Underfitting**, High Variance = **Overfitting**).
- ✅ *Numerical gradient $\frac{f(a+\epsilon)-f(a)}{\epsilon}$ se používá pro **gradient checking**.* → **TRUE**.

### Otevřená otázka (vzor)
> **Why does Mini-batch GD + Momentum outperform vanilla SGD?**
> Mini-batch GD averages gradients over a small subset (e.g. 32–64), reducing single-sample noise while staying fast and vectorized. Momentum adds an exponentially weighted moving average of past gradients, damping orthogonal oscillations and accelerating along consistent descent directions.

---

## 2. Classification & Regression (`ml_02`)

### Jádro (Intuice & klíčové pojmy)
- Páteř MLP (vrstvy, forward, backprop, GD) je na úloze nezávislá (**task-agnostic**). Typ úlohy určují **pouze dvě volby**: **aktivace výstupní vrstvy** a **loss funkce**.
- **Proč pro klasifikaci Cross-Entropy a NE MSE:** MSE měří číselnou vzdálenost, kdežto klasifikace porovnává pravděpodobnostní distribuce. Kombinace **MSE + Sigmoid/Softmax** má velmi plochý gradient právě tehdy, když je predikce extrémně špatná (učení se zpomalí). **Cross-Entropy + Sigmoid/Softmax** dává čistý gradient vůči logitům rovný $(\hat{y} - y)$ — velká chyba = silný opravný signál.

### Kompletní matice úloh (`ml_02`)
| Úloha | Výstupní neurony & Aktivace | Rozsah / Vlastnost | Loss funkce | Predikce |
|---|---|---|---|---|
| **Regression** | 1 (nebo $m$) **Linear (identity)** | $\hat{y} \in \mathbb{R}$ (bez ořezu) | **MSE** (trestá velké chyby víc)<br>**MAE** (robustní k outlierům) | Přímá hodnota $\hat{y}$ |
| **Binary Class.** | 1 **Sigmoid**: $\frac{1}{1+e^{-z}}$ | $\hat{y} \in (0,1)$ | **Binary Cross-Entropy (BCE)** | Práh (typicky $0.5$) |
| **Multi-class** (výlučné) | $K$ **Softmax**: $\frac{e^{z_k}}{\sum_j e^{z_j}}$ | $\sum_{k=1}^K \hat{y}_k = 1$ | **Categorical Cross-Entropy (CCE)** $= -\log \hat{y}_{k^*}$ | $\arg\max_k \hat{y}_k$ |
| **Multi-label** (nevýlučné) | $K$ **nezávislých Sigmoid** | Součet $\ne 1$ | **BCE** na každém neuronu zvlášť (průměr) | Práh pro každý label |

### T/F chytáky
- ❌ *Multi-label klasifikace používá na výstupu Softmax.* → **FALSE** (třídy se nevylučují, potřebujeme $K$ nezávislých Sigmoid + BCE).
- ❌ *Regresní výstup používá ReLU nebo Sigmoid pro omezení hodnot.* → **FALSE** (používá lineární/identickou aktivaci, aby pokryl celé $\mathbb{R}$).
- ✅ *BCE je speciální případ CCE pro $K=2$ a Softmax je zobecnění Sigmoidu pro $K>2$.* → **TRUE**.

### Otevřená otázka (vzor)
> **Explain why Cross-Entropy is paired with Softmax/Sigmoid instead of MSE.**
> When Softmax or Sigmoid saturates on a confident wrong prediction, MSE's derivative shrinks near zero and slows learning down. Pairing Softmax/Sigmoid with Cross-Entropy cancels the saturation term, yielding a clean logit gradient $(\hat{y} - y)$ proportional to the error.

---

## 3. CNNs & Vision Transformers (`ml_03`)

### Jádro (Intuice & klíčové pojmy)
- **Weight sharing:** Stejný malý filtr (kernel) klouže po celém obrázku → dramaticky méně parametrů než MLP a translační ekvivariance. **Padding** chrání okraje a rozměr; **Pooling** (Max/Avg) snižuje prostorové rozlišení.
- **Receptive Field (RF):** Oblast vstupního obrázku, kterou vidí jeden neuron: $RF_l = RF_{l-1} + (k - 1)\cdot \text{Stride}_{\text{total}}$. Roste s větším kernelem, stridem $>1$ a poolingem.
- **Proč dvě $3\times 3$ konvoluce porazí jednu $5\times 5$ (VGG):** (1) **Stejné RF** ($5\times 5$), (2) **více nelinearity** (dvě ReLU místo jedné), (3) **méně parametrů** ($3\cdot 3 + 3\cdot 3 = 18$ vs. $25$).
- **$1\times 1$ konvoluce (Point-wise):** Nemění $W\times H$, kombinuje kanály: $Out_j = \sum_i In_i W_{i,j} + b_j$. Slouží jako **channel bottleneck** (redukce kanálů před drahým $3\times 3$/$5\times 5$) + přidává nelinearitu.
- **Global Average Pooling (GAP):** Zprůměruje každou feature mapu $W\times H\times C \to 1\times 1\times C$ před Softmaxem. Má **0 trénovatelných parametrů**, eliminuje obří FC vrstvy (80–90 % vah), snižuje overfitting.
- **ResNet ($y = F(x) + x$):** Vyřešil degradaci velmi hlubokých sítí a mizení gradientů (viz vzorová odpověď níže).
- **Vision Transformer (ViT):** CNN mají jen **lokální** receptivní pole. ViT rozseká obraz na patche (např. $16\times 16$) → lineární projekce → **přičtení Position Embeddings** → Transformer Encoder (**globální Self-Attention už od 1. vrstvy**) → MLP head. Potřebuje obří data (JFT-300M).

### Přehled architektur (`ml_03`)
| Architektura | Klíčová inovace |
|---|---|
| **LeNet-5 (1998)** | První CNN na číslice ($28\times 28$), `tanh` + `AvgPool` |
| **AlexNet (2012)** | Vítěz ILSVRC 2012, **ReLU**, MaxPool, Dropout 0.5 v FC(4096) |
| **VGG (2014)** | Uniformní malé **$3\times 3$** konvoluce až do 19 vrstev |
| **GoogLeNet / Inception** | Paralelní $1\times 1, 3\times 3, 5\times 5$ větve + **$1\times 1$ bottleneck** |
| **ResNet (2015)** | **Skip connections** $y = F(x) + x$, Basic ($3\times 3, 3\times 3$) i Bottleneck ($1\times 1 \to 3\times 3 \to 1\times 1$) bloky, 100+ vrstev |
| **DenseNet (2016)** | Husté propojení **každé vrstvy s každou další** v bloku (znovupoužití features) |
| **MobileNet (2017)** | **Depthwise separable convolutions** (oddělení prostorové a kanálové konvoluce) |
| **EfficientNet (2019)** | **Compound scaling** (vyvážené škálování hloubky, šířky i rozlišení) |

### T/F chytáky
- ❌ *GAP má $W\times H\times C$ trénovatelných parametrů.* → **FALSE** (**0 trénovatelných parametrů**).
- ❌ *$1\times 1$ konvoluce zmenšuje šířku a výšku obrázku.* → **FALSE** (zachovává $W, H$, mění jen počet kanálů $C$).
- ❌ *ViT zná polohu patchů automaticky bez position embeddings.* → **FALSE** (Self-Attention je bez pořadí, position embeddings jsou nutné).

### Otevřená otázka (vzor — reálná Q2 za 24 b!)
> **Explain intuitively how a residual block $y = F(x) + x$ helps in: 1. forward pass, 2. backward pass.**
> 1. **Forward pass:** The skip connection passes input features $x$ directly forward; if a deeper layer is redundant, pushing $F(x) \to 0$ trivially learns the identity mapping $y = x$, preventing accuracy degradation.
> 2. **Backward pass:** The derivative $\frac{\partial y}{\partial x} = \frac{\partial F(x)}{\partial x} + 1$ adds a constant $+1$ term, creating a direct gradient highway back to early layers even when weights in $F(x)$ are very small (prevents vanishing gradients).

---

## 4. Autoencoders, VAE & U-Net (`ml_04`)

### Jádro (Intuice & klíčové pojmy)
- **Autoencoder (AE):** Nesupervizovaná komprese vstupu do úzkého hrdla (**bottleneck**) a rekonstrukce zpět. Symetrie enkodéru a dekodéru je běžná, **ne povinné pravidlo**. V Conv AE je kritické `same` padding (zachování okrajů pro dekodér).
- **Aplikace AE:** (1) **Outlier Analysis** (trénink na normálních datech → anomálie mají vysokou chybu rekonstrukce), (2) **Denoising AE** (vstup se šumem → čistý výstup), (3) **Image Coloring** (šedá → barva).
- **Proč standardní AE neumí generovat:** Mapuje vstupy na **diskrétní body**; prostor mezi nimi je nedefinovaný, takže náhodně navzorkovaný bod dekóduje jen šum. **VAE** (Kingma & Welling, 2013) mapuje vstupy na **pravděpodobnostní oblaka** $\mathcal{N}(\mu, \sigma^2)$ — oblaka se překrývají a tvoří spojitý latentní prostor (lze plynule interpolovat i dělat vektorovou aritmetiku).
- **VAE Loss (záporné ELBO):**
  $$L = \underbrace{-\mathbb{E}_{z\sim Q}[\log P(x|z)]}_{\text{Reconstruction (MSE/BCE)}} + \underbrace{D_{KL}(Q(z|x)\,\|\,P(z))}_{\text{KL "Rubber Band" k }\mathcal{N}(0,1)}$$
  - **Proč Log Probability:** Násobení pixelových pravděpodobností dává podtečení ($10^{-5000}$, floating-point underflow); logaritmus převede součin na bezpečný součet.
  - **KL "Rubber Band":** Bez KL by síť odsunula oblaka do nekonečna bez překryvu (nulová recon chyba, ale děravý prostor). KL je přitahuje k $\mathcal{N}(0,1)$.
- **Reparameterization Trick:** Náhodné vzorkování $z \sim \mathcal{N}(\mu, \sigma^2)$ není diferencovatelné (gradient neprojde náhodným uzlem). Přesuneme náhodnost do externího $\epsilon \sim \mathcal{N}(0,1)$:
  $$z = \mu + \sigma \odot \epsilon$$
  Teď gradient teče hladce přes $\mu$ a $\sigma$.
- **Rozšíření:** **$\beta$-VAE** ($\beta > 1$ u KL) vynucuje **disentangled** reprezentaci (nezávislé faktory). **VQ-VAE** nahrazuje spojitý prostor diskrétním **codebookem** (tokeny). **LDM** (Stable Diffusion) spouští difuzi v komprimovaném latentním prostoru VAE. **MAE (Masked AE)** maskuje ~75 % patchů obrázku; ViT enkodér zpracovává **jen viditelné patche**, dekodér doplní mask tokeny a rekonstruuje pixely.
- **U-Net ("Almost Autoencoder"):** Bottleneck ztrácí přesné prostorové detaily (rozmazané hrany při MRI segmentaci). U-Net přidává **Skip Connections**, které kopírují a **konkatenují** mapy z enkodéru do dekodéru před ztrátou rozlišení → spojuje sémantický kontext s přesnou lokalizací (MRI segmentace nádorů, překlad modalit T1→T2/CT).

### Srovnání redukce dimenze (`ml_04`)
| Metoda | Typ mapování | Parametrická (umí nová data)? | Poznámka |
|---|---|---|---|
| **PCA** | Lineární | Ano | Lineární AE + MSE se naučí **totožný podprostor** |
| **Autoencoder / VAE** | Nelineární | **Ano** | Enkodér lze nasadit na nová neviděná data |
| **t-SNE / UMAP** | Grafový manifold (2D/3D) | **Ne** (non-parametric) | Jen pro vizualizaci; **Parametric UMAP** učí NN enkodér UMAP cross-entropy ztrátou |

### T/F chytáky
- ❌ *Enkodér a dekodér autoenkodéru musí být vždy přesně symetrické.* → **FALSE** (je to zvyk, ne striktní pravidlo).
- ❌ *Enkodér v Masked Autoencoderu (MAE) zpracovává i maskované patche.* → **FALSE** (enkodér vidí **pouze viditelné patche**; mask tokeny vkládá až dekodér).
- ✅ *Lineární AE s MSE najde stejný podprostor jako PCA.* → **TRUE**.

### Otevřená otázka (vzor)
> **Why does U-Net need skip connections compared to a plain convolutional autoencoder?**
> The autoencoder bottleneck preserves high-level semantics ("there is a tumor") but loses fine high-frequency spatial coordinates, producing blurry boundaries. U-Net skip connections concatenate high-resolution encoder feature maps directly into the decoder, combining deep semantic context with exact spatial localization.

---

## 5. Recurrent Neural Networks (`ml_05`)

### Jádro (Intuice & klíčové pojmy)
- **Proč paměť:** Dense a CNN jsou bezpaměťové. RNN udržuje skrytý stav $h_t = \tanh(W_h h_{t-1} + W_x x_t)$, $y_t = W_y h_t$, takže slovo `"is"` ve větě *"The color of magic is..."* má kontext předpovědět `"octarine"`.
- **BPTT & Gradienty:** Rozbalení sítě přes $T$ kroků a aplikace chain rule = **Backpropagation Through Time** (**Truncated BPTT** dělí dlouhé sekvence na bloky kvůli paměti). Opakované násobení maticemi přes $T$ kroků způsobuje **vanishing gradients** (zapomene dlouhý kontext) nebo **exploding gradients** (váhy divergují).
  - **Gradient Clipping** ($g = \frac{g}{\|g\|}\tau$ při $\|g\| > \tau$) opravuje **exploding gradients** (NE vanishing!).
- **Teacher Forcing:** Místo vlastní predikce $\hat{y}_{t-1}$ krmíme do dalšího kroku pravý target $y_{t-1}$ → rychlejší konvergence BPTT. Riziko: **Exposure Bias** (při testu pravý target neexistuje a chyby se nabalují).
- **Bidirectional RNN (Bi-RNN):** Dvě nezávislé RNN (dopředu $\overrightarrow{h}_t$ a dozadu $\overleftarrow{h}_t$), jejich stavy se **konkatenují**. Skvělé pro offline NLP, **nepoužitelné pro live zero-latency streaming** (nezná budoucí vstupy).
- **Sequence AE vs. S-VAE:** Seq-AE komprimuje sekvenci do jednoho deterministického $z \approx h_T$; S-VAE mapuje $h_T$ na $(\mu, \sigma^2)$ pro generování textu.

### Sekvenční paradigmata & Buňky (`ml_05`)
| Paradigma | Příklad ze slidů | | Buňka | Mechanismus & PyTorch výstup | Trade-off |
|---|---|---|---|---|---|
| **One-to-Many** | Image Captioning | | **Vanilla RNN** | $h_t = \tanh(\dots)$ · `(out, h_n)` | Málo parametrů, ale mizící/explodující gradienty |
| **Many-to-One** | Sentiment Analysis | | **LSTM** | Oddělený **cell state $c_t$** + 3 brány (**input**=write, **output**=read, **forget**=reset) · `(out, (h_n, c_n))` | Řeší dlouhou paměť / vanishing gradient; víc parametrů, pomalejší |
| **Many-to-Many (Synced)** | Video Classification (per-frame) | | **GRU** | Sloučený $c_t$ a $h_t$; 2 brány (**update $z_t$**, **reset $r_t$**) · `(out, h_n)` | Rychlejší trénink než LSTM, mírně méně expresivní |
| **Many-to-Many (Async)** | Machine Translation (Seq2Seq) | | | | |

### T/F chytáky
- ❌ *Gradient clipping řeší problém mizících (vanishing) gradientů.* → **FALSE** (řeší **exploding** gradients; vanishing řeší LSTM/GRU).
- ❌ *Teacher forcing odstraňuje exposure bias.* → **FALSE** (teacher forcing **způsobuje** exposure bias).
- ❌ *GRU má oddělený cell state $c_t$ stejně jako LSTM.* → **FALSE** (GRU spojuje cell a hidden state do jediného $h_t$).

### Otevřená otázka (vzor — reálná Q4!)
> **True or False + justify: A bidirectional RNN is ideal for live speech transcription where every word must appear immediately as spoken.**
> **FALSE.** A bidirectional RNN computes both forward and backward hidden states, requiring future words that have not been spoken yet. In zero-latency live streaming transcription, future context is unavailable.

---

## 6. NLP & Word Embeddings (`ml_06`)

### Jádro (Intuice & klíčové pojmy)
- **Language Modeling:** Předpovídá rozdělení dalšího slova $P(x_{t+1} \mid x_t, \dots, x_1)$. NLP je **AI-complete** (plná sémantická nejednoznačnost, např. *"I made her duck"* má 5 významů).
- **n-Gram LM:** Markovův předpoklad (závisí jen na $n-1$ předchozích slovech). Problém: malé $n$ generuje nesmysly, velké $n$ trpí na **sparsity problem** (přesný n-gram v korpusu nikdy nenastal) + exploze velikosti.
- **Fixed-Window Neural LM:** One-hot → embeddings → konkatenace → hidden → softmax. Řeší sparsity a roste lineárně, **ALE** okno je fixní a **váhy nejsou sdílené** napříč pozicemi v okně.
- **Reprezentace slov:** **WordNet** (ruční sítě synonym — chybí nová slova/kontext). **One-Hot** (ortogonální vektory, `motel · hotel = 0`, žádná podobnost). **Distribuční hypotéza:** význam slova určují slova v jeho okolí.
- **Word2Vec (SG vs. CBOW) & GloVe:**
  - **Skip-Gram (SG):** ze středového slova $w_t$ predikuje okolní kontextová slova.
  - **CBOW:** z kontextových slov predikuje středové slovo $w_t$.
  - **GloVe:** kombinuje silné stránky SG a CBOW (globální statistika), rychlý trénink.
  - **Pozor:** **Word2Vec i GloVe jsou context-independent** (1 pevný vektor na slovo bez ohledu na větu). Kontextově závislé embeddingy potřebují modely jako **ELMo** (nebo BERT).
- **Machine Translation:** Statistický MT (Bayesovo pravidlo $\arg\max_y P(x|y)P(y)$: translation model $P(x|y)$ z paralelního korpusu + language model $P(y)$ z monolingválního). **Seq2Seq NMT + Attention** (end-to-end RNN enkodér–dekodér) má lepší plynulost, ale horší interpretabilitu a kontrolu.
- **Abstraktivní sumarizace (See et al., 2016):**
  - **Pointer-Generator network:** umožňuje **kopírovat OOV slova** (jména, čísla) přímo ze zdrojového textu.
  - **Coverage mechanismus:** sleduje historii pozornosti a **eliminuje opakování slov** (*"usain usain"*).

### T/F chytáky
- ❌ *One-hot vektory synonym mají vysoký skalární součin.* → **FALSE** (jsou ortogonální, skalární součin = 0).
- ❌ *Word2Vec a GloVe vytvářejí kontextově závislé vektory.* → **FALSE** (jsou **context-independent**).
- ❌ *Window Neural LM sdílí váhy mezi jednotlivými pozicemi okna.* → **FALSE** (váhy v okně sdílené nejsou).

### Otevřená otázka (vzor)
> **Explain what problems Pointer-Generator and Coverage solve in abstractive Seq2Seq summarization.**
> A plain Seq2Seq+Attention model fails on rare out-of-vocabulary (OOV) words like names and gets stuck repeating phrases. Pointer-Generator lets the decoder copy OOV words directly from the source text, while Coverage tracks past attention weights to penalize and prevent word repetitions.

---

## 7. Transformers & BERT (`ml_07`)

### Jádro (Intuice & klíčové pojmy)
- **Proč Transformer nahradil RNN:** RNN jsou sekvenční (nelze paralelizovat přes čas). Transformer zahazuje rekurenci a vše počítá **paralelně** pomocí pozornosti.
- **Scaled Dot-Product Attention:** Každý token má 3 projekce: **Query $Q$** (co hledám), **Key $K$** (co nabízím), **Value $V$** (můj obsah):
  $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
- **Positional Encoding (PE):** Attention nemá pojem o pořadí (**přičítá se** k token embeddingům).
  - *Sinusoidal PE:* $\sin / \cos$ s různými frekvencemi → **generalizuje/interpoluje i na delší sekvence**, než viděl při tréninku.
  - *Learned PE:* flexibilní, ale **omezené délkou sekvencí z tréninku**.
- **Multi-Head Attention (MHA):** Několik paralelních hlav ($W_i^Q, W_i^K, W_i^V$) zachytí různé vztahy současně (syntax + sémantika). 3 módy v Transformeru: (1) **Encoder self-attention** (všechny pozice), (2) **Decoder masked self-attention** (jen předchozí), (3) **Encoder-Decoder cross-attention** (dekodér se dívá na výstup enkodéru).
- **Trénink vs. Inference:**
  - *Trénink:* **Teacher forcing** + cílová sekvence **posunutá doprava o 1** (`<sos>` na začátek) + **causal mask** (nevidí budoucnost). Loss se počítá vůči **původní neposunuté** sekvenci.
  - *Inference (autoregresivní):* enkodér zpracuje zdroj jednou, dekodér startuje s `<sos>` a token po tokenu generuje až do `<eos>`.
- **BERT (Encoder-only):** Non-directional / obousměrný kontext z obou stran. Vstup = součet **Token + Segment (A/B) + Position** embeddingů se speciálními tokeny `[CLS]` a `[SEP]`. Pre-trénink společně minimalizuje dvě ztráty:
  1. **MLM (Masked Language Model):** 15 % tokenů nahrazeno `[MASK]`, loss se počítá **POUZE na maskovaných tokenech**.
  2. **NSP (Next Sentence Prediction):** 50 % pravá následující věta, 50 % náhodná; klasifikace z výstupu `[CLS]`.
- **BERT Fine-tuning:** Klasifikace vět = vrstva nad **`[CLS]`**; Question Answering (SQuAD) = 2 vektory pro **start/end** odpovědi; NER = klasifikátor nad **každým tokenem**.

### T/F chytáky
- ❌ *Positional encodings se ke vstupním embeddingům konkatenují.* → **FALSE** (**přičítají se**).
- ❌ *BERT používá Encoder i Decoder a MLM loss počítá přes všechny tokeny.* → **FALSE** (**pouze Encoder**; MLM loss jen na **15 % maskovaných tokenů**).
- ❌ *Během tréninku Transformeru se loss počítá proti right-shifted cílové sekvenci.* → **FALSE** (proti **původní neposunuté** sekvenci).

### Otevřená otázka (vzor — reálná Q6!)
> **Why must positional encodings be added to token embeddings? What happens to "Dog bites man" and "Man bites dog" without them?**
> Self-attention is permutation-equivariant and has no built-in notion of token order, so positional encodings inject word position into each token vector. Without them, both sentences form the exact same multiset of embeddings and produce identical (merely reordered) representations — the encoder cannot tell who bit whom.

---

## 8. Object Detection (`ml_08`)

### Jádro (Intuice & klíčové pojmy)
- **Detection vs. Segmentation:** Detekce predikuje boxy $(x,y,w,h)$ + třídu; segmentace pixelové masky.
- **Anchor → RoI → Bounding Box:** *Anchors* (předdefinované šablony poměrů/měřítek) → *RoIs* (kandidátní oblasti na feature mapě) → *Bounding Box* (finální predikce s offsety $\Delta x, \Delta y, \Delta w, \Delta h$).
- **Metriky:** **IoU** $= \frac{\text{Area of Overlap}}{\text{Area of Union}}$ (TP typicky $> 0.5$). **mAP** = průměr plochy pod Precision–Recall křivkou (AP) přes všechny třídy.
- **Proč nestačí jednoduché CNN:** Fixní 4hodnotová hlava neumí proměnlivý počet objektů; hrubé Sliding Window na tisících výřezů je moc pomalé.
- **Multi-Task Loss:** $L = L_{\text{cls}} + \lambda \cdot \mathbb{I}_{\text{obj}} \cdot L_{\text{box}}$ ($\mathbb{I}_{\text{obj}}$ vypíná box loss pro pozadí!). $L_{\text{cls}}$ = CE nebo **Focal Loss** (proti převaze pozadí); $L_{\text{box}}$ = **Smooth L1** (R-CNN) nebo **GIoU/DIoU/CIoU** (moderní YOLO).
- **RoI Pooling vs. RoI Align (Mask R-CNN):** RoI Pooling dvakrát zaokrouhluje souřadnice (kvantizační chyba posune masku o pixely). **RoI Align** nic nezaokrouhluje — drží přesné floaty a používá **bilineární interpolaci** ze 4 nejbližších buněk.
- **Anchor-Free & NMS-Free evoluce:** **YOLOv8** je **anchor-free** (každý grid point přímo regreduje 4 vzdálenosti ke hranám boxu: $d_{\text{top}}, d_{\text{bottom}}, d_{\text{left}}, d_{\text{right}}$) + má **decoupled head** (zvlášť klasifikace a regrese). **YOLOv10 / YOLO26** jsou **NMS-free**. **DETR** používá Object Queries + **Hungarian 1-to-1 bipartite matching loss**, takže každý objekt dostane jediný dotaz → **nepotřebuje NMS**; **RT-DETR** to zrychluje Hybrid Enkodérem.

### R-CNN, YOLO & Anotační formáty (`ml_08`)
| Model | Klíčový posun | | Formát | Soubory & Souřadnice |
|---|---|---|---|---|
| **R-CNN** | Selective Search + CNN zvlášť pro každý výřez + SVM (~0.05 FPS) | | **MS COCO** | 1 JSON · `[xmin, ymin, w, h]` **absolutní** (levý horní roh) |
| **Fast R-CNN** | CNN **1× na celý obraz** + RoI Pooling (stále Selective Search!) | | **YOLO** | 1 TXT/obr · `[cls, xc, yc, w, h]` **normalizované $[0,1]$** (střed) |
| **Faster R-CNN** | **RPN** (s anchory) nahrazuje Selective Search | | **PASCAL VOC** | 1 XML/obr · `[xmin, ymin, xmax, ymax]` **absolutní** (dva rohy) |
| **Mask R-CNN** | 3. větev pro masku + **RoI Align** (bilineární interpolace) | | | |
| **YOLOv1** | Grid $S\times S\times (B\cdot 5+C)$, v lossu $\sqrt{w},\sqrt{h}$ (chyba víc bolí malé boxy) + **NMS** | | | |

### T/F chytáky
- ❌ *Fast R-CNN odstraňuje Selective Search.* → **FALSE** (odstraňuje ho až **Faster R-CNN** pomocí RPN).
- ❌ *DETR potřebuje Non-Maximum Suppression (NMS).* → **FALSE** (Hungarian 1-to-1 matching zajistí unikátní boxy).
- ❌ *Bounding box loss se počítá i pro negativní/prázdné anchory pozadí.* → **FALSE** (brání tomu indikátor $\mathbb{I}_{\text{obj}}$).

### Otevřená otázka (vzor)
> **Why did Mask R-CNN replace RoI Pooling with RoI Align?**
> RoI Pooling quantizes (rounds) floating-point coordinates twice when mapping proposals to the feature map and dividing into bins, creating spatial misalignment. While coarse boxes tolerate this shift, pixel-accurate instance masks fail; RoI Align keeps exact float coordinates and uses bilinear interpolation across the 4 nearest cells.

---

## 9. Generative Models (`ml_09`)

### Jádro (Intuice & klíčové pojmy)
- **Generative vs. Discriminative:** Diskriminativní modeluje $p(Y|X)$ (hranice tříd); generativní $p(X,Y)$ nebo $p(X)$ (všechny textury a závislosti dat).
- **Generative Trilemma** (Kvalita × Rychlost × Pokrytí módů): **GAN** (kvalita + rychlost, špatné pokrytí = **mode collapse**); **VAE** (rychlost + pokrytí, rozmazaná kvalita); **Diffusion / Flow Matching** (kvalita + pokrytí, dříve pomalé — Flow Matching to řeší).
- **GAN (Goodfellow, 2014):** $G$ nikdy nevidí reálné obrázky přímo — učí se jen z gradientů přes zmrazený $D$. Rovnováha: $D$ na 50 % přesnosti.
  - *Původní minmax loss saturuje* když $D$ snadno pozná fake ($D(G(z))\approx 0 \implies$ plochý gradient). Fix 1: **Non-saturating loss** ($\max \log D(G(z))$). Fix 2: **WGAN-GP** (místo JS divergence měří **Earth Mover's / Wasserstein-1 distance** přes **Critic** bez sigmoidy + **1-Lipschitz Gradient Penalty**).
- **GAN varianty:** **DCGAN** (strided conv), **cGAN** (podmínka $y$), **Pix2Pix** (párový) vs. **CycleGAN** (nepárový překlad), **StyleGAN** (**AdaIN**), **InfoGAN** (maximalizuje Mutual Information pro interpretovatelné faktory), **AC-GAN** (pomocný klasifikátor na $D$).
- **DDPM & DDIM:**
  - *Forward:* Closed-form trik spočítá libovolně zašuměný krok $x_t$ v **1 kroku**: $x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon$. **Cosine schedule** uchovává jemnou strukturu déle než **Linear**.
  - *Trénink ($L_{\text{simple}}$):* Síť (U-Net / DiT) predikuje **přidaný šum $\epsilon$** (MSE).
  - *DDIM:* Deterministické odšumování ($\sigma_t=0$) zkrátí 1000 kroků na 20–50.
- **Řízení generace (Text-to-Image):** **Cross-Attention** v U-Netu: **Image features = Query $Q$**, **Text embeddings (CLIP/T5) = Key $K$, Value $V$**. **Classifier-Free Guidance (CFG):** při tréninku se text $c$ v ~10 % zahodí; při inferenci $\hat{\epsilon} = \epsilon(\emptyset) + w(\epsilon(c)-\epsilon(\emptyset))$ ($w>1$ zvyšuje věrnost promptu na úkor diverzity a saturace).
- **LDM, DiT & Flow Matching (2026 standard):** **LDM** (Stable Diffusion) běží v latentním prostoru VAE (ne v pixelech!). **DiT** mění U-Net za Vision Transformer. **Flow Matching** (Flux, SD3) učí přímé deterministické **Optimal Transport** trajektorie $x_t = (1-t)x_0 + tx_1$ → špičková kvalita za **4–8 kroků**.
- **Metriky & Video:** **FID** (Fréchet Inception Distance — kvalita + diverzita, **nižší = lepší**); **CLIP Score** (shoda textu a obrazu); Video = **Spatial-Temporal Attention** pro časovou konzistenci; etika = **SynthID** vodoznak + RLHF.

### T/F chytáky
- ❌ *Vyšší FID znamená kvalitnější generované obrázky.* → **FALSE** (FID je vzdálenost distribucí — **nižší = lepší**).
- ❌ *V DDPM musíme při tréninku provést $t$ sekvenčních kroků pro získání $x_t$.* → **FALSE** (closed-form vzorec spočítá $x_t$ v **1 kroku**).
- ❌ *Vyšší CFG scale $w$ zvyšuje věrnost promptu i diverzitu vzorků.* → **FALSE** (zvyšuje věrnost promptu, ale **snižuje diverzitu**).

### Otevřená otázka (vzor)
> **Why did Flow Matching replace standard Diffusion in 2026 models like Flux / SD3?**
> Standard diffusion follows curved stochastic trajectories requiring 20–50+ denoising steps. Flow Matching trains Continuous Normalizing Flows along straight Optimal Transport paths $x_t = (1-t)x_0 + t x_1$ with constant velocity targets $(x_1 - x_0)$, reaching high image quality in just 4–8 steps.

---

## 10. Time Series Analysis (`ml_10`)

### Jádro (Intuice & klíčové pojmy)
- **Forecasting vs. Regression:** Predikuje budoucnost z historie (limity předvídatelnosti: dostatek dat, známé faktory, zda predikce sama ovlivní cíl jako u akcií, délka horizontu). Proměnné: **Endogenous** (predikovaný cíl) vs. **Exogenous** (vnější vlivy). Zarovnání: **Shifting** (časový posun), **Resampling** (frekvence).
- **Direct vs. Cumulative (Recursive):** *Cumulative* (1 krok a zpětná vazba → **kumulace chyby** + exposure bias); *Direct* (predikuje horizont přímo → **nulová kumulace chyby**).
- **Klasické ML limity:** **Stromové modely (LightGBM/XGBoost) neumí extrapolovat trend** (listy vrací jen průměry trénovacích hodnot). Oprava: dekompozice/diferencování + zpožděné příznaky (**Minimum Lag Rule: $\text{min\_lag} \ge H$**, jinak únik budoucích dat!).
- **Vlastnosti & Stacionarita:** **Trend** (dlouhodobý směr), **Seasonality** (pevná kalendářní frekvence), **Cycle** (nepravidelná frekvence — cyklická řada **může být stacionární**). Stabilizace rozptylu = **Log / Box-Cox**; stabilizace průměru = **Differencing**; rozklad = **STL** ($y_t = T_t + S_t + R_t$).
- **Metriky & Evaluace:** **MAPE** selhává pro $y_i=0$; **SMAPE** vystřelí na 200 % při nule; **$R^2$ není dle slidů vhodné pro nelineární modely**. Náhodné k-fold CV je zakázáno (future leakage)! Použij **Fixed Window CV** (férovější srovnání) nebo **Expanding Window CV** (realističtější pro periodický re-trénink). Rezidua nesmí mít autokorelaci (zbyl signál) ani nenulový průměr (bias).
- **Global DL & Pravděpodobnostní predikce:** 1 globální model na tisícovky řad ($X \in \mathbb{R}^{B\times L\times C}$); 3 typy vstupů (minulé pozorované, známé budoucí kovariáty jako svátky/počasí, statická metadata). **DeepAR** (LSTM + Gaussian NLL) vs. **Pinball Loss** (kvantilové hlavy: pro $q=0.9$ trestá podstřelení **9× víc** než přestřelení).
- **RevIN (Reversible Instance Normalization):** Každé okno normalizuje jeho vlastním $(\mu_x, \sigma_x)$ před vstupem do sítě a stejnými čísly denormalizuje výstup → řeší posun trendu v testovacích datech.

### Přehled DL architektur (`ml_10`)
| Model | Princip ze slidů |
|---|---|
| **TCN** | **Causal** (levý padding, žádný únik budoucnosti) + **Dilated** ($d_l=2^{l-1}$): $\text{RF} = 1 + (k-1)(2^M-1)$ |
| **N-BEATS / N-HiTS** | Čisté MLP, **Doubly Residual** (částečný Forecast + Backcast odečtený od vstupu), Trend/Fourier báze |
| **DLinear** | Rozklad klouzavým průměrem + 2 lineární vrstvy — porazil naivní bodové Transformery |
| **PatchTST** | Časové **patche** (jako ViT) + **Channel Independence** (sdílené váhy) |
| **iTransformer** | **Obrácené osy:** Self-Attention **přes proměnné**, FFN **přes čas** |
| **TFT** | **Variable Selection Networks (XAI)** + statické enkodéry + LSTM + Attention + kvantily |
| **Chronos / TimesFM** | Foundation modely: Chronos kvantizuje řadu do **4096 binů** a krmí ji do T5 LLM |

### T/F chytáky
- ❌ *Stromové modely jako LightGBM přirozeně extrapolují rostoucí lineární trend.* → **FALSE** (listy vrací průměry trénovacích cílů).
- ❌ *Cyklická časová řada nikdy nemůže být stacionární.* → **FALSE** (cyklus nemá pevnou periodu — stacionární být může; stacionaritu ničí trend a sezónnost).
- ❌ *V iTransformeru počítá Self-Attention vztahy mezi časovými kroky.* → **FALSE** (je invertovaný: Attention přes proměnné, FFN přes čas).

### Otevřená otázka (vzor)
> **Why do naive point-wise Transformers struggle on time series, and how do PatchTST and iTransformer fix this?**
> Single scalar time steps carry low semantic density and point-wise self-attention is permutation-invariant with $O(L^2)$ cost, overfitting noise. PatchTST groups steps into local temporal patches (like ViT) to capture shape and shrink sequence length, while iTransformer embeds each variable's full series as one token so attention models cross-variable correlations and FFNs model time.

---

## 11. Graph Neural Networks (`ml_11`)

### Jádro (Intuice & klíčové pojmy)
- **Proč MLP nestačí na grafy $(X, A)$:** Grafy mají proměnlivý počet uzlů/sousedů a žádné pevné prostorové pořadí. MLP vyžaduje fixní rozměr a není **permutation invariant**.
- **Paměť:** Hustá matice $A$ má $O(N^2)$ (pro $10^6$ uzlů ~4 TB). **Sparse COO (`edge_index`)** ukládá jen hrany $[2, |E|]$ → paměť $O(|E|)$.
- **Invariance vs. Equivariance:** Úloha na úrovni celého grafu je **permutation invariant** ($f(PX, PAP^T)=f(X,A)$); vrstva pro uzly musí být **permutation equivariant** ($L(PX, PAP^T)=P\cdot L(X,A)$). Proto GCN sdílí jedinou matici vah $W$ pro všechny sousedy.
- **Kipf & Welling GCN:** Prosté $AHW$ zapomíná vlastní rysy uzlu ($A_{ii}=0$) a exploduje pro uzly s vysokým stupněm (huby). Řešení = **self-loops** $\tilde{A} = A + I$ + **symetrická normalizace stupněm**:
  $$H^{(l+1)} = \sigma\!\left(\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2} H^{(l)} W^{(l)}\right)$$
- **Modely:** **MPNN** (obecný Message+Aggregate → Update); **GAT** (učí se pozornost $\alpha_{ij}$ z rysů sousedů, nejen z pevného stupně); **GraphSAGE** (**induktivní** — vzorkuje ego-sítě, konkatenace $[h_v \| \text{AGG}]$, zobecňuje na nové neviděné uzly/grafy, kdežto plný **GCN je transduktivní**).
- **Expresivní síla (GIN):** `MEAN` a `MAX` nerozeznají velikost multisetů ($\{1,1\}$ vs. $\{1,1,1,1\}$). **GIN** používá injektivní **`SUM`** + MLP (síla **Weisfeiler–Lehmanova testu**).
- **3 úrovně úloh:** Node-level, **Edge-level / Link Prediction** ($\sigma(h_u^T h_v)$ — **nutný Negative Sampling** neexistujících hran + BCE, jinak predikuje všude 1!), Graph-level (**Global Readout** + **Block-Diagonal mini-batching** bez paddingu). Edge features přidává Edge-MPNN nebo GATv2.
- **Over-Smoothing (proč nemáme 100vrstvé GNN):** Kvůli **Small-World fenoménu** dosáhne 5–6 vrstev téměř celého grafu; opakované průměrování funguje jako low-pass filtr a všechny embeddingy uzlů splynou do jediného vektoru. Opravy: **GCNII** (reziduální vazba na $H^{(0)}$), **JK-Net** (konkatenace všech vrstev), **DropEdge** (náhodné mazání hran). **R-GCN** má vlastní $W_r$ pro každý typ relace v heterogenních grafech.
- **Velké sjednocení:** Standardní Transformer bez kauzální masky je matematicky **GAT na úplném (complete) grafu**.

### T/F chytáky
- ❌ *Vrstva GNN pro klasifikaci uzlů musí být permutation invariant.* → **FALSE** (musí být **permutation equivariant**; invariance platí pro celý graf).
- ❌ *MEAN a MAX agregátory mají stejnou expresivní sílu jako SUM v GIN.* → **FALSE** (neumí spočítat násobnost sousedů; SUM + MLP odpovídá WL testu).
- ✅ *Link prediction vyžaduje negative sampling, jinak síť predikuje 1 pro všechny dvojice.* → **TRUE**.

### Otevřená otázka (vzor)
> **Why can't we stack 50–100 GCN layers like ResNet-50 in computer vision?**
> Each GNN layer expands the receptive field by 1 hop. Because real graphs exhibit the small-world phenomenon, 5–6 hops already cover nearly the entire graph, and repeated neighborhood averaging acts as a Laplacian low-pass filter — all node embeddings converge to the same vector (**over-smoothing**), making nodes indistinguishable.

---

## ★ Master Matching tahák (5 min před zkouškou)

| Problém / Pojem | Řešení / Mechanismus ze zkoušky |
|---|---|
| Internal Covariate Shift | **Batch Normalization** (standardizace vrstvy per batch) |
| Mizící LR v Adagradu | **RMSprop** (EWMA čtverců gradientů místo kumulativní sumy) |
| Ztráta lokálních detailů v AE při segmentaci | **U-Net Skip Connections** (konkatenace map z enkodéru do dekodéru) |
| Nespojitý latentní prostor v AE | **VAE** (pravděpodobnostní oblaka + KL divergence "rubber band") |
| Gradient nejde přes náhodný vzorek $z$ v VAE | **Reparameterization Trick**: $z = \mu + \sigma \odot \epsilon$ |
| Kvantizační chyba RoI Pooling u masek | **RoI Align** (přesné floaty + bilineární interpolace) |
| Odstranění duplicitních boxů v CNN vs DETR | **NMS** (CNN/YOLO v1–v8) vs **Hungarian 1-to-1 Loss** (DETR, bez NMS) |
| Exploding gradients v BPTT | **Gradient Clipping** ($g = \frac{g}{\|g\|}\tau$) |
| OOV slova a opakování slov v sumarizaci | **Pointer-Generator** (OOV kopírování) + **Coverage** (proti opakování) |
| Pořadí slov v Transformeru | **Positional Encoding** (přičteno k token embeddingům) |
| Saturace minmax lossu v GANu / JS divergence | **Non-saturating loss** / **WGAN-GP** (Critic + 1-Lipschitz GP) |
| Extrapolace trendu u časových řad | **RevIN** / dekompozice / diferencování (stromové modely neumí extrapolovat) |
| Splývání vektorů v hluboké GNN | **Over-Smoothing** → opravy: **GCNII**, **JK-Net**, **DropEdge** |
| Rozlišení izomorfních struktur v GNN | **GIN** (injektivní **SUM** + MLP místo MEAN/MAX) |
