# test_peft_quick.py
"""
Teste rápido de PEFT (LoRA/DoRA) com Supervised Contrastive Learning
no sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2.

Objetivos:
- Validar a injeção de LoRA/DoRA no backbone Hugging Face.
- Confirmar que o forward mantém o grafo de gradientes.
- Comparar FULL fine-tuning, LoRA e DoRA em um teste sintético mínimo.

IMPORTANTE:
- As dez frases abaixo são apenas um teste de integração, não um benchmark.
- A métrica de separação é diagnóstica e não mede generalização.
- FULL treina todos os parâmetros; LoRA/DoRA congelam a base.
"""

import gc
import time
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# Evita falhas de impressão em terminais Windows com codificação cp1252.
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError, ValueError):
        pass
from sentence_transformers import SentenceTransformer
from peft import LoraConfig, inject_adapter_in_model


# =========================
# CONFIGURAÇÃO
# =========================
MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SEED = 42
STEPS = 30
BATCH = 16
RANK = 8
ALPHA = 16
LEARNING_RATE_FULL = 2e-5
LEARNING_RATE_PEFT = 1e-4
WEIGHT_DECAY = 1e-2
TEMPERATURE = 0.07
MAX_GRAD_NORM = 1.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Se True, testa nomes e gradientes antes de executar todos os steps.
RUN_PREFLIGHT = True


# =========================
# DADOS SINTÉTICOS DE TESTE
# =========================
TEXTS = [
    # Tóxicos
    "Você é um idiota, não sabe de nada.",
    "Que ideia brilhante, parabéns pela contribuição.",  # sarcasmo contextual
    "Certas pessoas não deveriam nem falar.",
    "Pqp, que merda você fez dessa vez?",
    "Volta pra tua casa, aqui não é teu lugar.",
    # Não toxicos
    "Gostei muito do seu ponto de vista.",
    "Podemos discordar com respeito.",
    "Obrigado pela explicação detalhada.",
    "Concordo parcialmente, mas entendo seu lado.",
    "Interessante, não tinha pensado por esse ângulo.",
]
LABELS = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]


# =========================
# UTILITÁRIOS
# =========================
def set_seed(seed: int) -> None:
    """Define seeds para tornar o teste mais reproduzível."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_backbone(sentence_model: SentenceTransformer):
    """Localiza o módulo Transformer Hugging Face dentro do SentenceTransformer."""
    for module in sentence_model:
        for attr in ("auto_model", "transformer", "model"):
            obj = getattr(module, attr, None)
            if obj is not None and hasattr(obj, "config") and hasattr(obj, "named_parameters"):
                return obj
    return None


def get_linear_leaf_names(backbone) -> Tuple[List[str], List[str]]:
    """Retorna nomes-folha e nomes completos dos módulos lineares."""
    leaf_names = sorted({
        name.rsplit(".", 1)[-1]
        for name, module in backbone.named_modules()
        if isinstance(module, torch.nn.Linear)
    })
    full_names = [
        name for name, module in backbone.named_modules()
        if name and isinstance(module, torch.nn.Linear)
    ]
    return leaf_names, full_names


def apply_peft(
    sentence_model: SentenceTransformer,
    method: str,
    r: int = RANK,
    alpha: int = ALPHA,
):
    """Injeta LoRA/DoRA e congela os pesos-base."""
    backbone = get_backbone(sentence_model)
    if backbone is None:
        raise RuntimeError("Backbone Hugging Face não encontrado no SentenceTransformer.")

    linear_leaves, _ = get_linear_leaf_names(backbone)

    # Prioriza nomes de atenção comuns em BERT/XLM-R; usa alternativas apenas
    # se os nomes principais não existirem.
    if all(name in linear_leaves for name in ("query", "value")):
        targets = ["query", "value"]
    elif all(name in linear_leaves for name in ("q_proj", "v_proj")):
        targets = ["q_proj", "v_proj"]
    else:
        raise RuntimeError(
            "Não foi possível identificar os módulos de atenção esperados. "
            f"Nomes-folha lineares encontrados: {linear_leaves}"
        )

    peft_kwargs = {
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": 0.05,
        "target_modules": targets,
        "bias": "none",
    }
    if method.lower() == "dora":
        peft_kwargs["use_dora"] = True
    elif method.lower() != "lora":
        raise ValueError(f"Metodo PEFT não suportado: {method}")

    config = LoraConfig(**peft_kwargs)
    inject_adapter_in_model(config, backbone, adapter_name="default")

    # Congela parâmetros-base e habilita somente parâmetros dos adaptadores.
    # Com DoRA, os parâmetros de magnitude também devem permanecer treináveis.
    trainable_names = []
    for name, parameter in backbone.named_parameters():
        is_adapter_parameter = "lora_" in name
        parameter.requires_grad_(is_adapter_parameter)
        if parameter.requires_grad:
            trainable_names.append(name)

    if not trainable_names:
        raise RuntimeError(
            "Nenhum parâmetro de adaptador ficou treinável após a injeção. "
            "Verifique a versão do PEFT e os nomes dos parâmetros."
        )

    n_trainable = sum(p.numel() for p in sentence_model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in sentence_model.parameters())
    return sentence_model, n_trainable, n_total, targets, trainable_names


def supcon_loss(embeddings: torch.Tensor, labels: torch.Tensor, temperature: float = TEMPERATURE):
    """Supervised Contrastive Loss, excluindo a diagonal dos denominadores."""
    embeddings = F.normalize(embeddings.float(), dim=-1)
    labels = labels.view(-1)
    n = embeddings.size(0)

    if n < 2:
        raise ValueError("SupCon requer pelo menos dois exemplos no batch.")

    similarities = embeddings @ embeddings.T / temperature
    self_mask = torch.eye(n, dtype=torch.bool, device=embeddings.device)
    positive_mask = (labels[:, None] == labels[None, :]) & ~self_mask

    logits = similarities.masked_fill(self_mask, float("-inf"))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)

    positives_per_anchor = positive_mask.sum(dim=1)
    valid_anchors = positives_per_anchor > 0
    if not valid_anchors.any():
        raise ValueError("Nenhum anchor tem exemplos positivos no batch.")

    positive_log_prob = log_prob.masked_fill(~positive_mask, 0.0).sum(dim=1)
    mean_positive_log_prob = (
        positive_log_prob[valid_anchors] / positives_per_anchor[valid_anchors]
    )
    return -mean_positive_log_prob.mean()


def differentiable_encode(
    sentence_model: SentenceTransformer,
    texts: List[str],
    device: str,
) -> torch.Tensor:
    """Produz embeddings com autograd ativo via forward do SentenceTransformer."""
    features = sentence_model.tokenize(texts)
    features = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in features.items()
    }
    output = sentence_model(features)
    if "sentence_embedding" not in output:
        raise RuntimeError("A saída do SentenceTransformer não contém sentence_embedding.")
    return output["sentence_embedding"]


@torch.no_grad()
def encode_for_evaluation(
    sentence_model: SentenceTransformer,
    texts: List[str],
    batch_size: int = 32,
) -> np.ndarray:
    """Codifica textos para avaliação sem gradientes."""
    sentence_model.eval()
    return sentence_model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )


def parameter_counts(model: torch.nn.Module) -> Tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def separation_metrics(embeddings: np.ndarray, labels: List[int]) -> Dict[str, float]:
    """Calcula similaridades intra/interclasse sem incluir a diagonal."""
    labels_array = np.asarray(labels)
    similarities = embeddings @ embeddings.T
    tox_mask = labels_array == 1
    ntox_mask = labels_array == 0

    tox_block = similarities[np.ix_(tox_mask, tox_mask)]
    ntox_block = similarities[np.ix_(ntox_mask, ntox_mask)]
    cross_block = similarities[np.ix_(tox_mask, ntox_mask)]

    def off_diagonal_mean(block: np.ndarray) -> float:
        if block.shape[0] < 2:
            return float("nan")
        mask = ~np.eye(block.shape[0], dtype=bool)
        return float(block[mask].mean())

    tox_sim = off_diagonal_mean(tox_block)
    ntox_sim = off_diagonal_mean(ntox_block)
    cross_sim = float(cross_block.mean())
    separation = (tox_sim + ntox_sim) / 2.0 - cross_sim

    return {
        "separation": float(separation),
        "tox_sim": tox_sim,
        "ntox_sim": ntox_sim,
        "cross_sim": cross_sim,
    }


def run_preflight(method: str = "lora") -> None:
    """Executa um passo e verifica se há gradientes nos parâmetros esperados."""
    print("\n[PRE-FLIGHT] Verificando forward, loss e gradientes...")
    set_seed(SEED)
    model = SentenceTransformer(MODEL_ID, device=DEVICE)

    if method == "full":
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        expected_trainable = [p for p in model.parameters() if p.requires_grad]
    else:
        model, _, _, targets, trainable_names = apply_peft(model, method)
        print(f"   Módulos-alvo: {targets}")
        print(f"   Parametros adaptadores (exemplos): {trainable_names[:5]}")
        expected_trainable = [p for p in model.parameters() if p.requires_grad]

    model.train()
    texts = [TEXTS[i] for i in (0, 1, 5, 6)]
    labels = torch.tensor([LABELS[i] for i in (0, 1, 5, 6)], device=DEVICE)

    embeddings = differentiable_encode(model, texts, DEVICE)
    loss = supcon_loss(embeddings, labels)
    if not loss.requires_grad:
        raise RuntimeError("A loss não está conectada ao grafo de autograd.")

    loss.backward()
    grad_params = [p for p in expected_trainable if p.grad is not None]
    if not grad_params:
        raise RuntimeError("Nenhum parâmetro treinável recebeu gradiente.")

    print(f"   Loss: {loss.item():.6f}")
    print(f"   Parametros treináveis com gradiente: {len(grad_params)}")
    del model
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    print("[PRE-FLIGHT] OK")


# =========================
# EXECUÇÃO
# =========================
def run_experiment():
    print(f"\n[INFO] Teste PEFT em {DEVICE}")
    print(f" Modelo: {MODEL_ID}")
    print(f" Steps: {STEPS} | Batch: {BATCH} | Rank: {RANK}")
    print(" Metodos: FULL, LoRA, DoRA")

    if BATCH < 4 or BATCH % 2 != 0:
        raise ValueError("BATCH deve ser par e >= 4 para manter as classes balanceadas.")

    if RUN_PREFLIGHT:
        run_preflight("full")
        run_preflight("lora")
        run_preflight("dora")

    results = {}
    class_indices = {
        label: [i for i, value in enumerate(LABELS) if value == label]
        for label in sorted(set(LABELS))
    }

    for method in ("full", "lora", "dora"):
        print(f"\n{'=' * 60}")
        print(f"Metodo: {method.upper()}")
        print("=" * 60)

        set_seed(SEED)
        model = SentenceTransformer(MODEL_ID, device=DEVICE)

        targets: Optional[List[str]] = None
        if method == "full":
            # FULL fine-tuning: todos os parâmetros treináveis.
            for parameter in model.parameters():
                parameter.requires_grad_(True)
        else:
            model, _, _, targets, trainable_names = apply_peft(model, method)
            print(f"   Módulos-alvo: {targets}")
            print(f"   Parametros de adaptador (exemplos): {trainable_names[:5]}")

        n_train, n_total = parameter_counts(model)
        if n_train == 0:
            raise RuntimeError(f"Nenhum parâmetro treinável no método {method}.")

        print(
            f"   Parametros treináveis: {n_train:,} / {n_total:,} "
            f"({100.0 * n_train / n_total:.4f}%)"
        )

        learning_rate = LEARNING_RATE_FULL if method == "full" else LEARNING_RATE_PEFT
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params,
            lr=learning_rate,
            weight_decay=WEIGHT_DECAY,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=STEPS
        )

        losses = []
        model.train()
        start_time = time.perf_counter()

        for step in range(STEPS):
            # Batch balanceado com reposição; duplicatas são possíveis neste teste pequeno.
            idx_tox = np.random.choice(class_indices[1], BATCH // 2, replace=True).tolist()
            idx_ntox = np.random.choice(class_indices[0], BATCH // 2, replace=True).tolist()
            batch_indices = idx_tox + idx_ntox
            np.random.shuffle(batch_indices)

            batch_texts = [TEXTS[i] for i in batch_indices]
            batch_labels = torch.tensor(
                [LABELS[i] for i in batch_indices],
                dtype=torch.long,
                device=DEVICE,
            )

            optimizer.zero_grad(set_to_none=True)
            embeddings = differentiable_encode(model, batch_texts, DEVICE)
            loss = supcon_loss(embeddings, batch_labels)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss não finita no método {method}, step {step}.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach().cpu().item()))

        elapsed_seconds = time.perf_counter() - start_time

        # Avaliação sem gradientes e sem dropout.
        model.eval()
        evaluation_embeddings = encode_for_evaluation(model, TEXTS)
        metrics = separation_metrics(evaluation_embeddings, LABELS)

        results[method] = {
            "n_params": n_train,
            "pct_params": 100.0 * n_train / n_total,
            "loss_start": float(np.mean(losses[:5])),
            "loss_end": float(np.mean(losses[-5:])),
            "separation": metrics["separation"],
            "tox_sim": metrics["tox_sim"],
            "ntox_sim": metrics["ntox_sim"],
            "cross_sim": metrics["cross_sim"],
            "elapsed_seconds": elapsed_seconds,
        }

        print(f"\n   Loss media inicial (5 steps): {results[method]['loss_start']:.4f}")
        print(f"   Loss media final (5 steps):   {results[method]['loss_end']:.4f}")
        print(f"   Separacao:                    {metrics['separation']:+.4f}")
        print(f"   Similaridade tox-tox:         {metrics['tox_sim']:.4f}")
        print(f"   Similaridade não-tox-não-tox: {metrics['ntox_sim']:.4f}")
        print(f"   Similaridade cruzada:         {metrics['cross_sim']:.4f}")
        print(f"   Tempo de treino:              {elapsed_seconds:.1f} s")

        del optimizer, scheduler, model
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    print(f"\n{'=' * 72}")
    print("RESUMO COMPARATIVO")
    print("=" * 72)
    print(f"{'Metodo':<8} {'Params treináveis':>18} {'% total':>10} {'Loss final':>12} {'Separacao':>12} {'Tempo(s)':>10}")
    print("-" * 72)
    for method, result in results.items():
        print(
            f"{method:<8} {result['n_params']:>18,} "
            f"{result['pct_params']:>9.4f}% "
            f"{result['loss_end']:>12.4f} "
            f"{result['separation']:>+12.4f} "
            f"{result['elapsed_seconds']:>10.1f}"
        )

    base = results["full"]
    lora = results["lora"]
    dora = results["dora"]

    checks = {
        "LoRA treina menos de 1% dos parâmetros": lora["pct_params"] < 1.0,
        "DoRA treina menos de 1% dos parâmetros": dora["pct_params"] < 1.0,
        "FULL loss final finita": np.isfinite(base["loss_end"]),
        "LoRA loss final finita": np.isfinite(lora["loss_end"]),
        "DoRA loss final finita": np.isfinite(dora["loss_end"]),
        "FULL separação finita": np.isfinite(base["separation"]),
        "LoRA separação finita": np.isfinite(lora["separation"]),
        "DoRA separação finita": np.isfinite(dora["separation"]),
        "LoRA delta de separacao vs FULL > -0.1": (lora["separation"] - base["separation"]) > -0.1,
        "DoRA delta de separacao vs FULL > -0.1": (dora["separation"] - base["separation"]) > -0.1,
    }

    print(f"\n{'=' * 72}")
    print("CRITERIOS DE DIAGNOSTICO")
    print("=" * 72)
    all_pass = True
    for description, passed in checks.items():
        print(f" [{'OK' if passed else 'FALHOU'}] {description}")
        all_pass = all_pass and bool(passed)

    print(f"\n{'=' * 72}")
    if all_pass:
        print("Todos os criterios de diagnostico passaram.")
        print("Isso indica viabilidade inicial de implementação, não eficácia generalizável.")
    else:
        print("Um ou mais criterios falharam. Revise os resultados antes de integrar.")
    print("=" * 72)

    return results


if __name__ == "__main__":
    run_experiment()
