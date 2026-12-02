import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("peft"), "Requires the training environment")
class AnswerLossTest(unittest.TestCase):
    def test_matches_full_projection_with_unequal_prompts_and_padding(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM

        from prepare_model import answer_loss

        config = Qwen3Config(
            vocab_size=32, hidden_size=32, head_dim=16, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            tie_word_embeddings=True,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = Qwen3ForCausalLM(config)
        # EOS=31, padding=0. Include the logits just before each answer begins.
        ids = torch.tensor([[10, 11, 12, 20, 21, 31, 0], [11, 18, 16, 24, 22, 25, 31]])
        labels = ids.clone()
        labels[0, :3] = -100
        labels[1, :4] = -100
        labels[0, 6] = -100
        batch = dict(input_ids=ids, labels=labels, attention_mask=ids.ne(0))
        full = model(**batch, use_cache=False).loss
        selected = answer_loss(model, **batch)
        torch.testing.assert_close(full, selected)
        params = list(model.parameters())
        for a, b in zip(torch.autograd.grad(full, params), torch.autograd.grad(selected, params)):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
