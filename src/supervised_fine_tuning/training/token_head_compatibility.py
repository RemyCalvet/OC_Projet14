"""Compatibilité des tokens PEFT avec la tête fusionnée de TRL 1.17."""

from peft.utils.other import TrainableTokensWrapper


def ensure_token_head_bias(model):
    """Exposer le biais nul de Qwen sans remplacer ses poids adaptés.

    PEFT expose ``weight`` sur son wrapper, mais pas ``bias`` demandé par TRL.
    La correction est locale au modèle et doit être réappliquée après chargement.
    """

    head = model.get_output_embeddings()

    if (
        isinstance(head, TrainableTokensWrapper)
        and not hasattr(head, "bias")
        and head.original_module.bias is None
    ):
        head.bias = None
