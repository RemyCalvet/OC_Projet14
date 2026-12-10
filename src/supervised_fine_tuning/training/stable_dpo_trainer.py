"""Préparer le DPO en conservant exactement le préfixe utilisé à l'inférence."""

from trl import DPOTrainer


class StableDpoTrainer(DPOTrainer):
    """Tokeniser séparément le contexte et les réponses sans fusion à leur frontière."""

    @staticmethod
    def tokenize_pair(example, processing_class, max_length=None):
        """Conserver les textes ChatML et les tokens complets du prompt de génération."""

        tokenizer = processing_class
        conversational = isinstance(example['prompt'], list)

        # Mettre les messages au format de dialogue attendu par le modèle.
        prompt = (tokenizer.apply_chat_template(example['prompt'], tokenize=False, add_generation_prompt=True)
                  if conversational else example['prompt'])
        output = {'prompt_ids': tokenizer.encode(prompt, add_special_tokens=False)}

        if max_length is not None and len(output['prompt_ids']) >= max_length:
            raise ValueError('Limite DPO trop courte : aucun token de réponse ne serait supervisé.')

        for field in ('chosen', 'rejected'):
            if conversational:
                # Mettre les messages au format de dialogue attendu par le modèle.
                full = tokenizer.apply_chat_template(example['prompt'] + example[field], tokenize=False)

                if not full.startswith(prompt):
                    raise ValueError('Le template DPO modifie le contexte lors de l’ajout de la réponse.')

                completion = full[len(prompt):]
            else:
                completion = example[field]

                if not completion.endswith(tokenizer.eos_token):
                    completion += tokenizer.eos_token

            output[field + '_ids'] = tokenizer.encode(completion, add_special_tokens=False)

            if not output[field + '_ids']:
                raise ValueError('Réponse DPO vide après tokenisation.')

        return output

    def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
        """Utiliser les mêmes préfixes pour chosen et rejected, sans exclure de paire."""

        return dataset.map(self.tokenize_pair,
            fn_kwargs={'processing_class': processing_class, 'max_length': args.max_length},
            desc=f'Tokenisation DPO stable : {dataset_name}')
