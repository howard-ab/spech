"""Small deterministic checks for the notebook's three implementations."""
import json
from pathlib import Path

import torch


def load_definitions():
    notebook = json.loads(Path(__file__).with_name("tts-hw.ipynb").read_text())
    namespace = {}
    for index in (2, 4, 5, 6, 7, 8, 10, 11):
        source = "".join(notebook["cells"][index]["source"])
        exec(compile(source, f"cell-{index}", "exec"), namespace)
    return namespace


def main():
    ns = load_definitions()
    KVCache, GPT, collate, generate = (ns[k] for k in ("KVCache", "GPT", "collate", "generate"))
    torch.manual_seed(4)
    cache = KVCache((2, 1, 5, 2), (2, 1, 5, 2))
    positions = torch.tensor([[1, 3], [0, 4]])
    k = torch.randn(2, 1, 2, 2)
    v = torch.randn_like(k)
    actual_k, actual_v = cache(positions, k, v)
    for row in range(2):
        torch.testing.assert_close(actual_k[row, :, positions[row]], k[row])
        torch.testing.assert_close(actual_v[row, :, positions[row]], v[row])
    print("OK: per-sequence KV writes")

    model = GPT(n_q=7, n_embd=32, n_layer=2, n_head=4, n_query_groups=2,
                head_size=8, intermediate_size=64, add_qkv_bias=False,
                bias=False, block_size=24, norm_eps=1e-5,
                tie_word_embeddings=False, scale_embeddings=False,
                text_vocab_size=64, audio_vocab_size=32, lm_head_bias=False,
                rotary_percentage=1.0, rope_condense_ratio=1, rope_base=10000).eval()
    text, forced, audio = collate(
        [torch.tensor([1, 2, 3]), torch.tensor([1, 4])], 63,
        [torch.zeros(7, 3, dtype=torch.long), torch.zeros(7, 2, dtype=torch.long)], 31,
        [torch.tensor([7, 8, 62]), torch.tensor([9, 62])],
    )
    assert text.tolist() == [[1, 2, 3], [63, 1, 4]]
    assert forced.tolist() == [[7, 8, 62], [9, 62, 63]]
    assert (audio[1, :, 0] == 31).all()
    print("OK: aligned left-padded inputs and right-padded answers")

    all_inputs = torch.cat([text[:, None, :], audio], dim=1)
    with torch.inference_mode():
        single = model(all_inputs[1:2, :, 1:])  # same prompt, no left padding
        model.set_kv_cache(2, device=torch.device("cpu"))
        model.valid_keys = torch.zeros((2, 24), dtype=torch.bool)
        model.valid_keys[:, :3] = text != 63
        batched = model(all_inputs, input_pos=torch.arange(3).expand(2, 3))
        for standalone, combined in zip(single, batched):
            torch.testing.assert_close(standalone[0, -1], combined[1, -1], rtol=1e-4, atol=1e-5)
        model.clear_kv_cache()
        params = dict(max_returned_tokens=12, temperature=0.0, top_k=1, top_p=0.0,
                      eos_id_a=30, eos_id_t=62, pad_id_a=31, pad_id_t=63)
        cached = generate(model, text, audio, use_kv_cache=True, **params)
        model.clear_kv_cache()
        plain = generate(model, text, audio, use_kv_cache=False, **params)
        for a, b in zip(cached, plain):
            torch.testing.assert_close(a, b)
        forced_tokens, _ = generate(model, text, audio, forced_input_ids=forced,
                                   use_kv_cache=True, **params)
        assert forced_tokens[0, :3].tolist() == [7, 8, 62]
        assert forced_tokens[1, :3].tolist() == [9, 62, 63]
    print("OK: cache/no-cache generation parity and forced text")


if __name__ == "__main__":
    main()
