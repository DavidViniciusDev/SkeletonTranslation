# Referências da literatura para cada ideia implementada

Associa cada ideia implementada no SkeLTrans (ver `TIMELINE.md`) aos artigos
da literatura relacionados. Cada referência foi conferida na web em
2026-12-08 (título, autores, ano e link); a lista completa, com o estado da
conferência, está na seção final.

**Tipo de relação:**

- **origem:** o artigo propôs a técnica que usamos;
- **inspiração:** adaptamos a ideia de outra área (fala, visão, tradução de texto);
- **comparação:** trabalho próximo em língua de sinais, útil para posicionar o nosso.

Itens que são prática de engenharia, sem artigo de referência direto, estão
marcados assim.

---

## 1. Ideias implementadas (mais recente primeiro)

### 2026-12-08 · Features extras H (cabeça), I (movimento das mãos) e J (relação entre as mãos)
- **Inspiração** — movimentos da cabeça (aceno, balanço) como marcadores gramaticais não manuais: Liu et al., 2014 [C3].
- **Inspiração** — parâmetros fonológicos (movimento, ponto de articulação, contato) como pistas para o reconhecimento: Kezar, Thomason e Sehyr, 2023 [S11].
- **Comparação** — features geométricas (ângulos e distâncias) calculadas sobre pontos do MediaPipe: Shin et al., 2021 [C4].

### 2026-11-24 · Pré-treino do decoder em Gloss2Text
- **Origem** — pré-treino progressivo do modelo de linguagem em glosas → texto antes do treino com vídeo: Chen et al., 2022 [S34].
- **Comparação** — o cenário Gloss2Text no PHOENIX-2014T: Camgoz et al., 2018 [S5]; Gloss2Text forte com Transformer: Yin e Read, 2020 [S35].

### 2026-11-23 · Pré-treino do encoder por masked pose modeling
- **Origem** — pré-treino autossupervisionado sobre poses de língua de sinais, reconstruindo partes mascaradas: Hu et al., 2021 (SignBERT) [S31].
- **Inspiração** — modelagem mascarada em texto: Devlin et al., 2019 (BERT) [S32]; em imagens, reconstruindo trechos escondidos: He et al., 2022 (MAE) [S33].

### 2026-11-22 · Data augmentation dos keypoints
- **Origem** — a receita usada (espelhamento, transformação espacial 2D, velocidade e ruído) com o mesmo extrator e a mesma normalização pelos ombros: Jiang et al., 2024 (SignCLIP) [S29].
- **Inspiração** — mudança de velocidade como augmentation em reconhecimento de fala: Ko et al., 2015 [S30].

### 2026-11-22 · Correções da extração (estado do Holistic e proporção da imagem)
- **Prática de engenharia.** As coordenadas normalizadas pela largura e pela altura da imagem e o rastreamento entre frames vêm do MediaPipe: Lugaresi et al., 2019 [S1]; Bazarevsky et al., 2020 [S2]; Zhang et al., 2020 [S3].

### 2026-11-10 · Encoder por conceitos
- **Origem** — comprimir a sequência do encoder juntando as posições que a CTC atribui ao mesmo rótulo: Gaido et al., 2021 [S17] (tradução de fala).
- **Comparação** — agrupar frames em unidades de sentido antes da tradução, sem glosas: Yin et al., 2023 (GASLT) [S18].

### 2026-11-09 · Seed, label smoothing, média de checkpoints e ajuste da decodificação
- **Origem (label smoothing)** — Szegedy et al., 2016 [S20]; análise do efeito: Müller, Kornblith e Hinton, 2019 [S21].
- **Origem (média de checkpoints)** — Popel e Bojar, 2018 [S22].
- **Origem (length penalty)** — Wu et al., 2016 [S23].
- **Origem (bloqueio de n-gramas repetidos)** — Paulus, Xiong e Socher, 2018 [S24].
- **Seed:** prática de engenharia.

### 2026-10-28 · Encoder por grafo do esqueleto
- **Origem** — convolução em grafo espaço-temporal sobre o esqueleto, com as partições de vizinhança usadas: Yan, Xiong e Lin, 2018 (ST-GCN) [S14].
- **Origem (grafo aprendido)** — Shi et al., 2019 (2s-AGCN) [S15].
- **Inspiração** — a convolução em grafo: Kipf e Welling, 2017 [S16].
- **Comparação** — GCN sobre esqueleto em reconhecimento de sinais: Jiang et al., 2021 (SAM-SLR) [S12].

### 2026-10-24 · Lr separado e encoder por partes
- **Inspiração (lr separado)** — taxas de aprendizado diferentes por parte do modelo no ajuste fino: Howard e Ruder, 2018 (ULMFiT, *discriminative fine-tuning*) [S19].
- **Comparação (encoder por partes)** — fluxos separados para mãos, rosto e corpo: Zhou et al., 2020 (STMC) [S13]; vários fluxos de keypoints no PHOENIX: Guan et al., 2024 (MSKA) [C5].

### 2026-10-19 · Critério de seleção por métrica
- **Prática de engenharia** (comum em tradução automática). As métricas: Papineni et al., 2002 (BLEU) [S25]; Post, 2018 (sacreBLEU) [S26]; Banerjee e Lavie, 2005 (METEOR) [S27].

### 2026-10-19 · Features extras A–F e normalização da entrada
- **Inspiração** — os parâmetros fonológicos (configuração de mão, orientação, ponto de articulação, movimento, não manuais) como pistas explícitas: Kezar, Thomason e Sehyr, 2023 [S11].
- **Comparação** — features geométricas sobre pontos do MediaPipe Hands: Shin et al., 2021 [C4]; articulações e ossos como entradas: Jiang et al., 2021 (SAM-SLR) [S12].
- **Comparação (normalização)** — padronizar os keypoints pela média e pelo desvio da base foi a melhor variante no SignCLIP: Jiang et al., 2024 [S29].

### 2026-10-13 · BLEU durante o treino e dump da configuração
- **Métricas** — [S25], [S26], [S27]. O registro da configuração é prática de engenharia (reprodutibilidade).

### 2026-09-29 · Downsampling temporal no encoder
- **Inspiração** — convoluções com passo 2 que reduzem o tempo antes do Transformer, em reconhecimento de fala: Dong, Xu e Xu, 2018 (Speech-Transformer) [S10]. *Conferir no PDF o detalhe das convoluções antes de citar.*

### 2026-09-29 · Suporte ao PHOENIX-2014T
- **Origem (base de dados)** — Camgoz et al., 2018 [S5].
- **Origem (WER de glosas junto com a tradução)** — Camgoz et al., 2020 [S6].
- **Métrica** — Zhang et al., 2020 (BERTScore) [S28].

### 2026-08-05 · Treino multi-GPU, gradient checkpointing e economia de memória
- **Multi-GPU (DDP)** — Li et al., 2020 [S39].
- **Gradient checkpointing** — Chen et al., 2016 [S36].
- **Precisão reduzida** — Micikevicius et al., 2018 [S38] (precisão mista; usamos bf16, uma variante).
- **Otimizador 8-bit** — Dettmers et al., 2022 [S37]; o AdamW: Loshchilov e Hutter, 2019 [S40].

### 2026-07-29 · Estrutura do projeto
- **Extração de keypoints** — MediaPipe [S1]; corpo (BlazePose) [S2]; mãos [S3]; rosto (FaceMesh) [S4].
- **Arquitetura encoder-decoder com CTC de glosas** — Vaswani et al., 2017 (Transformer) [S7]; Camgoz et al., 2020 [S6]; CTC: Graves et al., 2006 [S9]; decoder pré-treinado: Raffel et al., 2020 (T5) [S8].
- **Base de sinais isolados em Libras** — V-LIBRASIL [C1].
- **Síntese de frases a partir de sinais isolados:**
  - **comparação direta** (concatenação de vídeos do V-LIBRASIL para tradução): da Silva, Estevam e Menotti, 2024 [C2a];
  - **inspiração para as transições suaves:** Walsh, Saunders e Bowden, 2024 (*Sign Stitching*) [C2b]; transições geradas entre sinais: Tang et al., 2024 [C2d];
  - **comparação** (frases montadas como augmentation para tradução): Walsh, Ivashechkin e Bowden, 2025 [C2c].

---

## 2. Trabalho de comparação direta: tradução só com keypoints no PHOENIX

- **Guan et al., 2024 (MSKA) [C5]:** usa **só keypoints** (HRNet, COCO-WholeBody, 79 dos 133 pontos), em vários fluxos, e reporta **BLEU-4 29,03 no teste do PHOENIX-2014T** (27,63 na validação). É a referência mais próxima do SkeLTrans e mostra que resultados perto de 30 são possíveis só com esqueleto, com um extrator melhor e vários fluxos. Preprint no arXiv, sem conferência indicada.
- **Kim et al., 2022 [C6]:** tradução baseada em keypoints, sem glosas (não foi possível extrair o BLEU-4 no PHOENIX do PDF).

---

## 3. Lista de referências

**Estado da conferência:** (W) conferido na web em 2026-12-08, na página do arXiv, ACL Anthology, CVF, DBLP, ISCA ou do editor; (K) referência padrão, com identificador conhecido, conferida por amostragem.

### Referências centrais

- **[S1]** (W) Lugaresi, C., Tang, J., Nash, H., et al. *MediaPipe: A Framework for Building Perception Pipelines.* arXiv:1906.08172, 2019. https://arxiv.org/abs/1906.08172
- **[S2]** (W) Bazarevsky, V., Grishchenko, I., Raveendran, K., et al. *BlazePose: On-device Real-time Body Pose tracking.* CVPR Workshops (CV4ARVR), 2020. https://arxiv.org/abs/2006.10204
- **[S3]** (W) Zhang, F., Bazarevsky, V., Vakunov, A., et al. *MediaPipe Hands: On-device Real-time Hand Tracking.* CVPR Workshops (CV4ARVR), 2020. https://arxiv.org/abs/2006.10214
- **[S4]** (W) Kartynnik, Y., Ablavatski, A., Grishchenko, I., Grundmann, M. *Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs.* CVPR Workshops (CV4ARVR), 2019. https://arxiv.org/abs/1907.06724
- **[S5]** (K) Camgoz, N. C., Hadfield, S., Koller, O., et al. *Neural Sign Language Translation.* CVPR, 2018. https://openaccess.thecvf.com/content_cvpr_2018/html/Camgoz_Neural_Sign_Language_CVPR_2018_paper.html
- **[S6]** (K) Camgoz, N. C., Koller, O., Hadfield, S., Bowden, R. *Sign Language Transformers: Joint End-to-end Sign Language Recognition and Translation.* CVPR, 2020. https://arxiv.org/abs/2003.13830
- **[S7]** (K) Vaswani, A., Shazeer, N., Parmar, N., et al. *Attention Is All You Need.* NeurIPS, 2017. https://arxiv.org/abs/1706.03762
- **[S8]** (K) Raffel, C., Shazeer, N., Roberts, A., et al. *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.* JMLR 21(140), 2020. https://arxiv.org/abs/1910.10683
- **[S9]** (K) Graves, A., Fernández, S., Gomez, F., Schmidhuber, J. *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks.* ICML, 2006. https://doi.org/10.1145/1143844.1143891
- **[S10]** (W) Dong, L., Xu, S., Xu, B. *Speech-Transformer: A No-Recurrence Sequence-to-Sequence Model for Speech Recognition.* ICASSP, 2018, pp. 5884–5888. https://doi.org/10.1109/ICASSP.2018.8462506
- **[S11]** (W) Kezar, L., Thomason, J., Sehyr, Z. *Improving Sign Recognition with Phonology.* EACL, 2023, pp. 2732–2737. https://aclanthology.org/2023.eacl-main.200
- **[S12]** (W) Jiang, S., Sun, B., Wang, L., et al. *Skeleton Aware Multi-Modal Sign Language Recognition.* CVPR Workshops (ChaLearn), 2021, pp. 3413–3423. https://openaccess.thecvf.com/content/CVPR2021W/ChaLearn/html/Jiang_Skeleton_Aware_Multi-Modal_Sign_Language_Recognition_CVPRW_2021_paper.html
- **[S13]** (W) Zhou, H., Zhou, W., Zhou, Y., Li, H. *Spatial-Temporal Multi-Cue Network for Continuous Sign Language Recognition.* AAAI, 2020. https://arxiv.org/abs/2002.03187
- **[S14]** (K) Yan, S., Xiong, Y., Lin, D. *Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition.* AAAI, 2018. https://arxiv.org/abs/1801.07455
- **[S15]** (K) Shi, L., Zhang, Y., Cheng, J., Lu, H. *Two-Stream Adaptive Graph Convolutional Networks for Skeleton-Based Action Recognition.* CVPR, 2019. https://arxiv.org/abs/1805.07694
- **[S16]** (K) Kipf, T. N., Welling, M. *Semi-Supervised Classification with Graph Convolutional Networks.* ICLR, 2017. https://arxiv.org/abs/1609.02907
- **[S17]** (W) Gaido, M., Cettolo, M., Negri, M., Turchi, M. *CTC-based Compression for Direct Speech Translation.* EACL, 2021, pp. 690–696. https://aclanthology.org/2021.eacl-main.57
- **[S18]** (W) Yin, A., Zhong, T., Tang, L., et al. *Gloss Attention for Gloss-Free Sign Language Translation.* CVPR, 2023, pp. 2551–2562. https://openaccess.thecvf.com/content/CVPR2023/html/Yin_Gloss_Attention_for_Gloss-Free_Sign_Language_Translation_CVPR_2023_paper.html
- **[S19]** (K) Howard, J., Ruder, S. *Universal Language Model Fine-tuning for Text Classification.* ACL, 2018. https://aclanthology.org/P18-1031
- **[S20]** (K) Szegedy, C., Vanhoucke, V., Ioffe, S., et al. *Rethinking the Inception Architecture for Computer Vision.* CVPR, 2016. https://arxiv.org/abs/1512.00567
- **[S21]** (W) Müller, R., Kornblith, S., Hinton, G. *When Does Label Smoothing Help?* NeurIPS, 2019. https://arxiv.org/abs/1906.02629
- **[S22]** (W) Popel, M., Bojar, O. *Training Tips for the Transformer Model.* The Prague Bulletin of Mathematical Linguistics 110:43–70, 2018. https://doi.org/10.2478/pralin-2018-0002
- **[S23]** (K) Wu, Y., Schuster, M., Chen, Z., et al. *Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation.* arXiv:1609.08144, 2016. https://arxiv.org/abs/1609.08144
- **[S24]** (W+K) Paulus, R., Xiong, C., Socher, R. *A Deep Reinforced Model for Abstractive Summarization.* ICLR, 2018. https://arxiv.org/abs/1705.04304
- **[S25]** (K) Papineni, K., Roukos, S., Ward, T., Zhu, W.-J. *BLEU: a Method for Automatic Evaluation of Machine Translation.* ACL, 2002. https://aclanthology.org/P02-1040
- **[S26]** (K) Post, M. *A Call for Clarity in Reporting BLEU Scores.* WMT, 2018. https://aclanthology.org/W18-6319
- **[S27]** (K) Banerjee, S., Lavie, A. *METEOR: An Automatic Metric for MT Evaluation with Improved Correlation with Human Judgments.* ACL Workshop on Intrinsic and Extrinsic Evaluation Measures for MT and/or Summarization, 2005. https://aclanthology.org/W05-0909
- **[S28]** (K) Zhang, T., Kishore, V., Wu, F., et al. *BERTScore: Evaluating Text Generation with BERT.* ICLR, 2020. https://arxiv.org/abs/1904.09675
- **[S29]** (W) Jiang, Z., Sant, G., Moryossef, A., et al. *SignCLIP: Connecting Text and Sign Language by Contrastive Learning.* EMNLP, 2024, pp. 9171–9193. https://aclanthology.org/2024.emnlp-main.518
- **[S30]** (W) Ko, T., Peddinti, V., Povey, D., Khudanpur, S. *Audio Augmentation for Speech Recognition.* Interspeech, 2015, pp. 3586–3589. https://doi.org/10.21437/Interspeech.2015-711
- **[S31]** (W) Hu, H., Zhao, W., Zhou, W., et al. *SignBERT: Pre-Training of Hand-Model-Aware Representation for Sign Language Recognition.* ICCV, 2021, pp. 11087–11096. https://openaccess.thecvf.com/content/ICCV2021/html/Hu_SignBERT_Pre-Training_of_Hand-Model-Aware_Representation_for_Sign_Language_Recognition_ICCV_2021_paper.html
- **[S32]** (K) Devlin, J., Chang, M.-W., Lee, K., Toutanova, K. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL, 2019. https://aclanthology.org/N19-1423
- **[S33]** (K) He, K., Chen, X., Xie, S., et al. *Masked Autoencoders Are Scalable Vision Learners.* CVPR, 2022. https://arxiv.org/abs/2111.06377
- **[S34]** (W) Chen, Y., Wei, F., Sun, X., et al. *A Simple Multi-Modality Transfer Learning Baseline for Sign Language Translation.* CVPR, 2022, pp. 5120–5130. https://openaccess.thecvf.com/content/CVPR2022/html/Chen_A_Simple_Multi-Modality_Transfer_Learning_Baseline_for_Sign_Language_Translation_CVPR_2022_paper.html
- **[S35]** (W) Yin, K., Read, J. *Better Sign Language Translation with STMC-Transformer.* COLING, 2020, pp. 5975–5989. https://aclanthology.org/2020.coling-main.525
- **[S36]** (W) Chen, T., Xu, B., Zhang, C., Guestrin, C. *Training Deep Nets with Sublinear Memory Cost.* arXiv:1604.06174, 2016. https://arxiv.org/abs/1604.06174
- **[S37]** (W) Dettmers, T., Lewis, M., Shleifer, S., et al. *8-bit Optimizers via Block-wise Quantization.* ICLR, 2022. https://arxiv.org/abs/2110.02861
- **[S38]** (K) Micikevicius, P., Narang, S., Alben, J., et al. *Mixed Precision Training.* ICLR, 2018. https://arxiv.org/abs/1710.03740
- **[S39]** (W) Li, S., Zhao, Y., Varma, R., et al. *PyTorch Distributed: Experiences on Accelerating Data Parallel Training.* VLDB, 2020. https://arxiv.org/abs/2006.15704
- **[S40]** (K) Loshchilov, I., Hutter, F. *Decoupled Weight Decay Regularization.* ICLR, 2019. https://arxiv.org/abs/1711.05101

### Língua de sinais: dados, síntese e comparação

- **[C1]** (W) Rodrigues, A., Zanchettin, C. *V-LIBRASIL: a new dataset with signs in Brazilian Sign Language (Libras).* IEEE DataPort. https://doi.org/10.21227/v589-hn68 — trabalho base: Rodrigues, A. J. *V-LIBRASIL: Uma base de dados com sinais na Língua Brasileira de Sinais (Libras).* Dissertação de mestrado, UFPE, 2021. Não foi encontrado artigo revisado por pares.
- **[C2a]** (W) da Silva, D. V., Estevam, V., Menotti, D. *Less is More: Concatenating Videos for Sign Language Translation from a Small Set of Signs.* SIBGRAPI, 2024. https://arxiv.org/abs/2409.01506
- **[C2b]** (W) Walsh, H., Saunders, B., Bowden, R. *Sign Stitching: A Novel Approach to Sign Language Production.* BMVC, 2024. https://arxiv.org/abs/2405.07663
- **[C2c]** (W) Walsh, H., Ivashechkin, M., Bowden, R. *Using Sign Language Production as Data Augmentation to enhance Sign Language Translation.* arXiv:2506.09643, 2025. https://arxiv.org/abs/2506.09643
- **[C2d]** (W) Tang, S., He, J., Cheng, L., et al. *Discrete to Continuous: Generating Smooth Transition Poses from Sign Language Observation.* arXiv:2411.16810, 2024. https://arxiv.org/abs/2411.16810
- **[C3]** (W) Liu, J., Liu, B., Zhang, S., et al. *Non-manual grammatical marker recognition based on multi-scale, spatio-temporal analysis of head pose and facial expressions.* Image and Vision Computing 32(10):671–681, 2014. https://dblp.org/rec/journals/ivc/LiuLZYYMN14.html
- **[C4]** (W) Shin, J., Matsuoka, A., Hasan, M. A. M., Srizon, A. Y. *American Sign Language Alphabet Recognition by Extracting Feature from Hand Pose Estimation.* Sensors 21(17):5856, 2021. https://doi.org/10.3390/s21175856
- **[C5]** (W) Guan, M., Wang, Y., Ma, G., et al. *Multi-Stream Keypoint Attention Network for Sign Language Recognition and Translation.* arXiv:2405.05672, 2024. https://arxiv.org/abs/2405.05672
- **[C6]** (W) Kim, Y., Kwak, M., Lee, D., et al. *Keypoint based Sign Language Translation without Glosses.* arXiv:2204.10511, 2022. https://arxiv.org/abs/2204.10511

### Pontos a conferir antes de citar

- **[S10]:** confirmar no PDF que o Speech-Transformer reduz o tempo com convoluções de passo 2 (o resumo não detalha).
- **[S34]:** confirmar no PDF qual modelo de linguagem é pré-treinado no Gloss2Text (a lembrança é o mBART).
- **[S39]:** confirmar o volume e o número do PVLDB no DBLP.
- **[S24]:** a conferência (ICLR 2018) não aparece na página do arXiv; conferir no OpenReview.
- **[C5], [C2c], [C2d], [C6]:** preprints sem conferência indicada no arXiv; verificar se já foram publicados.
