"""Interface de linha de comando do treino/diagnóstico do modelo SLT.

Traduz os argumentos para ModelConfig/DataConfig/TrainConfig e despacha para o
smoke-test ou para o treino. O núcleo (models/trainer) não conhece o argparse.
"""

import argparse
import sys

from skeltrans.training.config import (SELECT_METRICS, DataConfig, ModelConfig,
                                       TrainConfig)
from skeltrans.training.data.features import format_groups, parse_groups
from skeltrans.training.models.concept_pooling import CONCEPT_BOUNDARIES, TEMPORAL_MODES
from skeltrans.training.models.landmark_encoder import ENCODER_TYPES
from skeltrans.training.diagnostics import smoke_test
from skeltrans.training.trainer import build_and_train

_MC, _DC, _TC = ModelConfig(), DataConfig(), TrainConfig()


def build_parser():
    ap = argparse.ArgumentParser(description="Passo 5 — Modelo SLT (LandmarkEncoder + PTT5 decoder).")
    ap.add_argument(
        "--smoke-test", action="store_true",
        help="Valida a arquitetura ponta-a-ponta (forward/backward/generate) com um T5 "
             "minusculo e dados aleatorios, na CPU, SEM baixar pesos nem exigir dados reais. "
             "Use para conferir a instalacao e a integracao encoder<->decoder rapidamente.")

    # ------------------------------ dados ------------------------------ #
    ap.add_argument(
        "--train-manifest",
        help="Caminho do manifesto JSON de TREINO. Aceita a lista plana "
             "[{features, text}, ...] ou o formato do Passo 4 "
             "{config, items:[{feature_file, pt_br}, ...]}. Cada item aponta para um .npy "
             "(T,115,9) de uma FRASE e seu texto-alvo em portugues. Obrigatorio para treinar "
             "(dispensado quando --smoke-test e usado).")
    ap.add_argument(
        "--val-manifest",
        help="Manifesto JSON de VALIDACAO (mesmo formato do treino). Ao fim de cada epoca "
             "mede a perda de validacao e salva o melhor checkpoint (best.pt). Opcional: sem "
             "ele, nao ha selecao do melhor modelo nem best.pt.")
    ap.add_argument(
        "--features-dir", default=_DC.features_dir,
        help="Pasta onde estao os .npy de features. Se informado, cada feature e buscada como "
             "<features-dir>/<basename>, ignorando o caminho gravado no manifesto. Util quando "
             "o manifesto e os .npy estao em pastas diferentes. Se omitido, caminhos relativos "
             "sao resolvidos em relacao ao proprio manifesto (e absolutos usados como estao).")

    # ------------------------------ modelo ----------------------------- #
    ap.add_argument(
        "--t5", default=_MC.t5_name,
        help="Identificador no Hugging Face (ou caminho local) do decoder pre-treinado a ser "
             "fine-tunado. Padrao: PTT5-base em portugues. O hidden desse modelo define o "
             "tamanho para o qual o adaptador do encoder projeta a memoria (cross-attention).")
    ap.add_argument(
        "--d-model", type=int, default=_MC.d_model,
        help="Dimensao oculta do Encoder de landmarks (projecao linear + Transformer). O plano "
             "usa 512. Se diferir do hidden do T5, um adaptador linear faz a ponte "
             "automaticamente. Deve ser divisivel por --nhead.")
    ap.add_argument(
        "--nhead", type=int, default=_MC.nhead,
        help="Numero de cabecas do Multi-Head Self-Attention em cada camada do encoder. "
             "Precisa dividir --d-model. Padrao: 8 (conforme o plano).")
    ap.add_argument(
        "--num-layers", type=int, default=_MC.num_layers,
        help="Quantidade de TransformerEncoderLayer empilhadas no encoder. O plano sugere de "
             "4 a 6; mais camadas = maior capacidade e custo. Padrao: 6.")
    ap.add_argument(
        "--ds-steps", type=int, default=_MC.ds_steps,
        help="Downsampling temporal do encoder: numero de convolucoes stride=2 aplicadas "
             "antes da pilha Transformer (T -> T / 2^n). Padrao 2 (reducao de 4x). Uma frase "
             "sintetizada tem ~500-800 frames para ~15 tokens de saida; reduzir T aproxima essa "
             "razao do regime em que o T5 foi pre-treinado e corta a memoria de self-attention "
             "por 4^n, permitindo subir o --batch-size. Use 0 para a arquitetura ORIGINAL "
             "(braco de controle do ablation; tambem e o valor assumido ao carregar checkpoints "
             "anteriores a esta flag).")
    ap.add_argument(
        "--dropout", type=float, default=_MC.dropout,
        help="Taxa de dropout no encoder (projecao, atencao e feed-forward), para regularizar "
             "contra overfitting as transicoes sinteticas. Padrao: 0.2 (conforme o plano).")
    ap.add_argument(
        "--use-ctc", action="store_true", default=_MC.use_ctc,
        help="Ativa a supervisao auxiliar de reconhecimento por CTC: um head sobre o encoder "
             "preve a sequencia de glosas (campo 'tokens' do manifesto), forcando o encoder a "
             "codificar identidade de sinal. Desligado por padrao (arquitetura original).")
    ap.add_argument(
        "--extra-features", default=_MC.extra_features, metavar="GRUPOS",
        help="Grupos de features extras, calculados sob demanda a partir das posicoes e "
             "acrescentados as 1035 colunas de cada frame (separados por virgula): "
             "A=configuracao de mao (176), B=orientacao da palma (6), C=ponto de "
             "articulacao (21), D=movimento (2), E=nao manuais (5), F=presenca (4), "
             "H=cabeca (6), I=movimento das maos (22), J=relacao entre maos e contato (12). "
             "Ex.: --extra-features A,F. Padrao: nenhum (entrada original). Combine com "
             "--input-norm: as escalas dos grupos sao diferentes. Ver EXTRA_FEATURES.md.")
    ap.add_argument(
        "--encoder-type", default=_MC.encoder_type, choices=list(ENCODER_TYPES),
        help="Projecao de entrada do encoder. 'flat' (padrao, o original): um Linear unico "
             "sobre as 1035 colunas do frame. 'parts': uma MLP por parte do corpo (pose, mao "
             "esq., mao dir., face, e as --extra-features num fluxo proprio) e uma camada de "
             "fusao. 'gcn': camadas de convolucao em grafo sobre o esqueleto (cada ponto e um "
             "no, os ossos sao arestas) e media por parte do corpo. O resto do encoder nao "
             "muda. Checkpoints de tipos diferentes nao se carregam entre si (o tipo e "
             "detectado pelos pesos). Ver ENCODER_PARTS.md e ENCODER_GCN.md.")
    ap.add_argument(
        "--temporal-mode", default=_MC.temporal_mode, choices=list(TEMPORAL_MODES),
        help="Como o encoder encurta o eixo do tempo antes do decoder. 'stride' (padrao, o "
             "original): o --ds-steps junta 2^n frames vizinhos, sem saber onde um sinal "
             "termina. 'concept': o Transformer de frames alimenta o CTC, cujos disparos "
             "marcam os sinais; os frames de cada sinal viram 1 vetor (pooling por atencao) e "
             "um segundo Transformer relaciona os sinais. O decoder recebe uma posicao por "
             "SINAL. Exige --use-ctc com --ctc-weight > 0. O modo e detectado pelos pesos ao "
             "carregar o checkpoint. Ver docs/encoders/concept.md.")
    ap.add_argument(
        "--concept-layers", type=int, default=_MC.concept_layers,
        help="So com --temporal-mode concept: camadas do Transformer entre sinais (o andar "
             "de cima). --num-layers continua sendo o andar de frames. Padrao: 2.")
    ap.add_argument(
        "--concept-queries", type=int, default=_MC.concept_queries,
        help="So com --temporal-mode concept: vetores de memoria por sinal (K). Com K>1 "
             "cada sinal e resumido por K atencoes diferentes, aliviando o gargalo de "
             "poucas posicoes por frase. Padrao: 1.")
    ap.add_argument(
        "--concept-boundaries", default=_MC.concept_boundaries, choices=list(CONCEPT_BOUNDARIES),
        help="So com --temporal-mode concept: fonte das fronteiras dos sinais NO TREINO. "
             "'align' (padrao): alinhamento forcado do CTC com as glosas verdadeiras (sempre "
             "1 sinal por glosa, inclusive no inicio do treino). 'greedy': argmax do CTC, "
             "como na inferencia. Validacao e inferencia usam sempre o greedy.")
    ap.add_argument(
        "--concept-greedy-prob", type=float, default=_MC.concept_greedy_prob,
        help="So com --concept-boundaries align: probabilidade de usar as fronteiras do "
             "greedy num lote de treino mesmo tendo as glosas, para aproximar o treino da "
             "inferencia (ex.: 0.3). Padrao: 0.")
    ap.add_argument(
        "--init-encoder", default=_TC.init_encoder, metavar="ENCODER_PT",
        help="Comeca o treino com os pesos de um encoder pre-treinado (o encoder.pt gerado "
             "por pretrain_encoder.py, por masked pose modeling) em vez de pesos aleatorios. "
             "O adaptador, o CTC e o andar de conceitos comecam do zero. A entrada e a "
             "arquitetura precisam ser as do pre-treino (--extra-features, --input-norm, "
             "--encoder-type, --d-model, --nhead, --num-layers, --ds-steps); se nao forem, "
             "o treino nao comeca. Com --input-norm, a media/desvio do pre-treino sao "
             "mantidos. Avaliacao e inferencia nao precisam deste arquivo (os pesos ficam "
             "no best.pt). Ver docs/encoders/pretrain.md.")
    ap.add_argument(
        "--input-norm", action="store_true", default=_MC.input_norm,
        help="Normaliza cada coluna da entrada (z-score) com media e desvio calculados no "
             "conjunto de TREINO antes do treino comecar. As estatisticas ficam no "
             "checkpoint e sao aplicadas sozinhas na avaliacao e na inferencia. "
             "Desligado por padrao.")

    # ------------------------------ treino ----------------------------- #
    ap.add_argument(
        "--epochs", type=int, default=_TC.epochs,
        help="Numero de epocas de treino (varreduras completas do conjunto de treino). Padrao: 30.")
    ap.add_argument(
        "--batch-size", type=int, default=_DC.batch_size,
        help="Numero de frases por passo de otimizacao. Limitado pela memoria da GPU; frases "
             "longas encarecem o passo por causa do padding ao maior T do lote. Padrao: 8.")
    ap.add_argument(
        "--lr", type=float, default=_TC.lr,
        help="Taxa de aprendizado inicial do AdamW. Sem --encoder-lr vale para todos os "
             "parametros (encoder do zero e decoder pre-treinado); com --encoder-lr, so para o "
             "decoder T5. Padrao: 1e-4.")
    ap.add_argument(
        "--encoder-lr", type=float, default=_TC.encoder_lr,
        help="Taxa de aprendizado separada para o encoder de landmarks e o head CTC, que "
             "comecam do zero; o decoder T5 pre-treinado fica com --lr. Ex.: --lr 5e-5 "
             "--encoder-lr 5e-4. O warmup e o decaimento linear valem para os dois. Padrao: "
             "nenhum (um lr so para tudo, o comportamento original).")
    ap.add_argument(
        "--warmup-steps", type=int, default=_TC.warmup_steps,
        help="Passos de aquecimento em que a taxa sobe linearmente de 0 ate --lr, antes do "
             "decaimento linear ate 0. Suaviza o inicio, quando o cross-attention ainda recebe "
             "features aleatorias do encoder. Padrao: 500.")
    ap.add_argument(
        "--grad-clip", type=float, default=_TC.grad_clip,
        help="Valor maximo da norma L2 dos gradientes (gradient clipping), para evitar explosao "
             "de gradiente e estabilizar o treino. Padrao: 1.0.")
    ap.add_argument(
        "--patience", type=int, default=_TC.patience,
        help="Early stopping: numero de epocas sem melhora no criterio de --select-by "
             "(padrao: val_loss) antes de parar. 0 (padrao) desativa e treina todas as "
             "--epochs. Requer --val-manifest. Com uma metrica, conta EPOCAS desde a melhor "
             "avaliacao (ex.: --eval-every 2 --patience 20 = 10 avaliacoes sem melhora).")
    ap.add_argument(
        "--min-delta", type=float, default=_TC.min_delta,
        help="Melhora minima no criterio de --select-by para contar como melhora: unidades "
             "de val_loss, ou pontos da metrica (ex.: 0.1 de BLEU-4). Padrao: 0.0 (qualquer "
             "melhora conta).")
    ap.add_argument(
        "--select-by", default=_TC.select_by, choices=list(SELECT_METRICS),
        help="Criterio que escolhe o best.pt e decide o early stopping. 'val_loss' (padrao) "
             "mantem o comportamento original. 'bleu1'..'bleu4' ou 'meteor' usam a metrica "
             "de traducao medida na validacao pelo --eval-every (obrigatorio nesse caso; usa "
             "--eval-beams); o checkpoint de menor val_loss passa a ser salvo em best_loss.pt "
             "para comparacao.")
    ap.add_argument(
        "--ctc-weight", type=float, default=_TC.ctc_weight,
        help="Peso da perda auxiliar de CTC na perda total (ce + peso*ctc). So tem efeito com "
             "--use-ctc. Padrao: 0.3.")
    ap.add_argument(
        "--label-smoothing", type=float, default=_TC.label_smoothing,
        help="Label smoothing na perda de traducao do decoder (tipico: 0.1): o alvo deixa de "
             "ser 100%% no token certo e reparte um pouco da probabilidade entre os demais, "
             "o que reduz o excesso de confianca num corpus pequeno. So no treino: a val_loss "
             "continua sendo a cross-entropy pura (comparavel entre execucoes). Padrao: 0 "
             "(desligado).")
    ap.add_argument(
        "--seed", type=int, default=_TC.seed,
        help="Semente de random/numpy/torch e da ordem dos lotes, para reproduzir uma "
             "execucao e medir a variacao entre sementes. Na CPU o resultado e identico; na "
             "GPU fica muito proximo, mas nao bit a bit (algumas operacoes CUDA, como o "
             "backward do CTC, nao sao deterministicas). Padrao: nenhuma.")
    ap.add_argument(
        "--log-loss-parts", type=int, default=_TC.log_loss_parts, metavar="N",
        help="So diagnostico, nao muda o treino. Grava em <out-dir>/loss_history.jsonl a CE e "
             "a CTC separadas (media por epoca, com a val_loss e as metricas da validacao "
             "na mesma linha) e, a cada N passos, o gradiente que cada perda manda para o "
             "encoder: as normas e o cosseno entre elas (> 0 cooperam, < 0 competem). O "
             "diagnostico de gradiente custa um backward extra nesses passos e fica "
             "desligado em DDP. Padrao: 0 (desligado). Sugestao: 50.")
    ap.add_argument(
        "--max-text-len", type=int, default=_DC.max_text_len,
        help="Comprimento maximo (em tokens) do texto-alvo na tokenizacao; textos maiores sao "
             "truncados. Controla o tamanho dos labels e o custo do decoder. Padrao: 64.")

    # ------------- data augmentation (so no treino; ver AUGMENTATION.md) ------------- #
    ap.add_argument(
        "--aug-speed", type=float, default=_DC.aug_speed, metavar="F",
        help="Muda a velocidade de cada frase por interpolacao, com fator sorteado em "
             "[1-F, 1+F] (ex.: 0.2). Velocidade e aceleracao sao recalculadas. 0 (padrao) desliga.")
    ap.add_argument(
        "--aug-spatial", type=float, default=_DC.aug_spatial, metavar="S",
        help="Rotacao (rad), escala e cisalhamento 2D sorteados com desvio S (ex.: 0.2, o do "
             "SignCLIP). 0 (padrao) desliga.")
    ap.add_argument(
        "--aug-noise", type=float, default=_DC.aug_noise, metavar="S",
        help="Ruido gaussiano nas posicoes, com desvio S em unidades da largura dos ombros "
             "(ex.: 0.001, o do SignCLIP). So nos pontos presentes. 0 (padrao) desliga.")
    ap.add_argument(
        "--aug-flip", action="store_true", default=_DC.aug_flip,
        help="Espelha metade das frases, trocando esquerda e direita (maos, pose e rosto). "
             "Desligado por padrao.")
    ap.add_argument(
        "--num-workers", type=int, default=_DC.num_workers,
        help="Numero de processos do DataLoader para carregar/coletar os .npy em paralelo. "
             "Aumente se o I/O de disco for gargalo; 0 desativa o multiprocessing. Padrao: 4.")
    ap.add_argument(
        "--log-every", type=int, default=_TC.log_every,
        help="Intervalo, em passos, para imprimir a perda media e a taxa de aprendizado atual "
             "durante a epoca. Padrao: 50.")
    ap.add_argument(
        "--out-dir", default=_TC.out_dir,
        help="Diretorio onde salvar os checkpoints por epoca (epochN.pt), o melhor (best.pt) e "
             "o tokenizer. Criado se nao existir. Padrao: 'checkpoints'.")
    ap.add_argument(
        "--device", default=_TC.device,
        help="Dispositivo de execucao: 'cuda' ou 'cpu'. Se omitido, usa CUDA quando disponivel "
             "e cai para CPU caso contrario.")
    ap.add_argument(
        "--low-vram", action="store_true", default=_TC.low_vram,
        help="Ativa otimizacoes de memoria de GPU (desligadas por padrao): (1) move para a CPU "
             "os blocos do encoder do T5, que nunca executam nesta arquitetura; (2) autocast "
             "bfloat16 no forward (exige GPU Ampere+; senao mantem fp32); (3) otimizador AdamW "
             "8-bit do bitsandbytes, se instalado. Nao muda a arquitetura nem o formato dos "
             "checkpoints. Detalhes em LOW_VRAM.md.")
    ap.add_argument(
        "--grad-checkpoint", action="store_true", default=_TC.grad_checkpoint,
        help="Ativa gradient checkpointing no LandmarkEncoder e no decoder T5: as ativacoes "
             "deixam de ser guardadas e sao recomputadas no backward. Corta drasticamente a "
             "VRAM de ativacoes (o gargalo com sequencias longas de frames), ao custo de "
             "~25-30%% de velocidade. Combine com --low-vram. Detalhes em LOW_VRAM.md.")

    # --------------- metricas de traducao durante o treino --------------- #
    ap.add_argument(
        "--eval-every", type=int, default=_TC.eval_every,
        help="A cada N epocas (e na ultima), gera traducoes para o conjunto de VALIDACAO e "
             "imprime BLEU-1..4 e METEOR, gravando o historico em <out-dir>/eval_history.jsonl. "
             "0 (padrao) desativa. Requer --val-manifest. Por padrao e so monitoramento; com "
             "--select-by <metrica> passa a decidir best.pt e early stopping. Nunca use o "
             "conjunto de teste aqui.")
    ap.add_argument(
        "--eval-beams", type=int, default=_TC.eval_beams,
        help="Largura do beam search na avaliacao durante o treino. Padrao: 1 (greedy, bem "
             "mais rapido); os valores ficam um pouco abaixo dos do evaluate_slt.py (beam 4), "
             "mas servem para acompanhar a tendencia.")
    ap.add_argument(
        "--eval-max-samples", type=int, default=_TC.eval_max_samples,
        help="Avalia so os N primeiros exemplos da validacao (deterministico). 0 (padrao) usa "
             "a validacao inteira. Util para conjuntos grandes ou em DDP (ver MULTI_GPU.md).")
    return ap


def args_to_configs(args):
    model_cfg = ModelConfig(t5_name=args.t5, d_model=args.d_model, nhead=args.nhead,
                            num_layers=args.num_layers, dropout=args.dropout,
                            ds_steps=args.ds_steps, use_ctc=args.use_ctc,
                            extra_features=format_groups(args.extra_features),
                            input_norm=args.input_norm, encoder_type=args.encoder_type,
                            temporal_mode=args.temporal_mode,
                            concept_layers=args.concept_layers,
                            concept_queries=args.concept_queries,
                            concept_boundaries=args.concept_boundaries,
                            concept_greedy_prob=args.concept_greedy_prob)
    data_cfg = DataConfig(train_manifest=args.train_manifest, val_manifest=args.val_manifest,
                          features_dir=args.features_dir, batch_size=args.batch_size,
                          num_workers=args.num_workers, max_text_len=args.max_text_len,
                          aug_speed=args.aug_speed, aug_spatial=args.aug_spatial,
                          aug_noise=args.aug_noise, aug_flip=args.aug_flip)
    train_cfg = TrainConfig(epochs=args.epochs, lr=args.lr, encoder_lr=args.encoder_lr,
                            warmup_steps=args.warmup_steps,
                            grad_clip=args.grad_clip, log_every=args.log_every,
                            out_dir=args.out_dir, device=args.device,
                            patience=args.patience, min_delta=args.min_delta,
                            ctc_weight=args.ctc_weight, low_vram=args.low_vram,
                            grad_checkpoint=args.grad_checkpoint,
                            eval_every=args.eval_every, eval_beams=args.eval_beams,
                            eval_max_samples=args.eval_max_samples,
                            eval_max_new_tokens=args.max_text_len,
                            select_by=args.select_by,
                            label_smoothing=args.label_smoothing, seed=args.seed,
                            log_loss_parts=args.log_loss_parts,
                            init_encoder=args.init_encoder)
    return model_cfg, data_cfg, train_cfg


def validate_init_encoder(args):
    """Mensagem de erro se o --init-encoder não servir para este treino (ou None).

    Roda antes de baixar o T5 e de ler os dados: a incompatibilidade aparece
    em segundos, e não depois de montar o modelo.
    """
    if not args.init_encoder:
        return None
    import os

    from skeltrans.training.encoder_init import (read_encoder, spec_from_model_config,
                                                 spec_mismatches)
    if not os.path.isfile(args.init_encoder):
        return f"--init-encoder: arquivo nao encontrado: {args.init_encoder}"
    try:
        ckpt = read_encoder(args.init_encoder)
    except Exception as exc:  # arquivo corrompido ou de outro formato
        return f"--init-encoder: {exc}"
    errors = spec_mismatches(ckpt["spec"], spec_from_model_config(args_to_configs(args)[0]))
    if errors:
        return ("--init-encoder nao combina com este treino (use as mesmas flags do "
                "pre-treino):\n  " + "\n  ".join(errors))
    return None


def validate_concept_args(args):
    """Mensagem de erro para combinações inválidas do modo 'concept' (ou None)."""
    if args.temporal_mode != "concept":
        return None
    if not args.use_ctc:
        return "--temporal-mode concept requer --use-ctc (o CTC define as fronteiras dos sinais)."
    if args.ctc_weight <= 0:
        return ("--temporal-mode concept requer --ctc-weight > 0: sem treinar o CTC, as "
                "fronteiras da validacao e da inferencia (greedy) ficam aleatorias.")
    if args.concept_layers < 1 or args.concept_queries < 1:
        return "--concept-layers e --concept-queries devem ser >= 1."
    if not 0.0 <= args.concept_greedy_prob <= 1.0:
        return "--concept-greedy-prob deve estar em [0, 1]."
    return None


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.smoke_test:
        smoke_test(device=args.device, use_ctc=args.use_ctc, ds_steps=args.ds_steps,
                   encoder_type=args.encoder_type, temporal_mode=args.temporal_mode,
                   concept_queries=args.concept_queries)
        return
    concept_error = validate_concept_args(args)
    if concept_error:
        sys.exit(concept_error)
    if not args.train_manifest:
        sys.exit("Faltou --train-manifest (ou use --smoke-test). Veja o cabecalho do arquivo.")
    if not 0.0 <= args.label_smoothing < 1.0:
        sys.exit("--label-smoothing deve estar em [0, 1).")
    if args.log_loss_parts < 0:
        sys.exit("--log-loss-parts deve ser >= 0.")
    if args.encoder_lr is not None and args.encoder_lr <= 0:
        sys.exit("--encoder-lr deve ser > 0.")
    if not 0.0 <= args.aug_speed < 1.0:
        sys.exit("--aug-speed deve estar em [0, 1) (o fator fica em [1-F, 1+F]).")
    if args.aug_spatial < 0 or args.aug_noise < 0:
        sys.exit("--aug-spatial e --aug-noise devem ser >= 0.")
    if args.eval_every < 0 or args.eval_beams < 1 or args.eval_max_samples < 0:
        sys.exit("--eval-every e --eval-max-samples devem ser >= 0 e --eval-beams >= 1.")
    try:
        parse_groups(args.extra_features)
    except ValueError as exc:
        sys.exit(f"--extra-features: {exc}")
    if args.eval_every and not args.val_manifest:
        sys.exit("--eval-every requer --val-manifest (as metricas sao medidas na validacao).")
    if SELECT_METRICS[args.select_by] and not args.eval_every:
        sys.exit(f"--select-by {args.select_by} requer --eval-every N (a metrica so e "
                 "calculada nas epocas de avaliacao).")
    init_error = validate_init_encoder(args)
    if init_error:
        sys.exit(init_error)
    build_and_train(*args_to_configs(args))


if __name__ == "__main__":
    main()
