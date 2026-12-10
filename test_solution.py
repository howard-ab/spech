"""Official insertion tests plus boundary/masking/gradient checks; no model downloads."""
import ast, json
from pathlib import Path
import torch
from torch import nn
# Load only the pure tensor implementation; avoid all Hugging Face downloads.
tree=ast.parse(Path(__file__).with_name('solution.py').read_text())
nodes=[]
for node in tree.body:
    if isinstance(node,ast.ClassDef) and node.name=='AudioAdapter': nodes.append(node)
    if isinstance(node,ast.ClassDef) and node.name=='AudioLLM':
        node.body=[f for f in node.body if isinstance(f,ast.FunctionDef) and f.name=='insert_audio_embeds']
        nodes.append(node)
    if isinstance(node,ast.FunctionDef) and node.name=='expand_mask': nodes.append(node)
code=compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),'solution-tensor-tests','exec')
# Postpone union annotation evaluation on older local Python interpreters.
exec(code,globals())
class AudioEmbeddingInsertionTests:
    """Test suite for insert_audio_embeds method."""
    
    def __init__(self, insert_audio_embeds_func):
        """
        Args:
            insert_audio_embeds_func: The static method to test
        """
        self.insert_func = insert_audio_embeds_func
        self.audio_token_id = 99999
        self.llm_dim = 128
        
    def test_single_audio_token_per_sample(self):
        """Test with exactly one audio placeholder per sample."""
        print("\n✓ Test 1: Single audio placeholder per sample")
        
        batch_size = 2
        text_seq_len = 5
        num_audio_tokens = 15  # Typical for Ultravox
        
        audio_embeds = torch.randn(batch_size, num_audio_tokens, self.llm_dim)
        text_embeds = torch.randn(batch_size, text_seq_len, self.llm_dim)
        
        # Each sample has exactly 1 audio placeholder at different positions
        input_ids = torch.tensor([
            [1, 2, self.audio_token_id, 3, 4],      # Audio at position 2
            [5, 6, 7, self.audio_token_id, 8]       # Audio at position 3
        ])
        
        labels = torch.tensor([
            [10, 20, 30, 40, 50],
            [60, 70, 80, 90, 100]
        ])
        
        combined_embeds, combined_labels = self.insert_func(
            audio_embeds, text_embeds, input_ids, labels, self.audio_token_id
        )
        
        # Expected: 5 - 1 + 15 = 19 tokens per sequence
        expected_len = text_seq_len - 1 + num_audio_tokens
        assert combined_embeds.shape == (batch_size, expected_len, self.llm_dim), \
            f"Expected shape {(batch_size, expected_len, self.llm_dim)}, got {combined_embeds.shape}"
        assert combined_labels.shape == (batch_size, expected_len), \
            f"Expected labels shape {(batch_size, expected_len)}, got {combined_labels.shape}"
        
        # Check audio positions have -100 labels
        # Batch 0: audio at positions 2-16 (15 tokens)
        for i in range(2, 2 + num_audio_tokens):
            assert combined_labels[0, i] == -100, \
                f"Audio position {i} should have -100 label, got {combined_labels[0, i]}"
        
        # Batch 1: audio at positions 3-17 (15 tokens)
        for i in range(3, 3 + num_audio_tokens):
            assert combined_labels[1, i] == -100, \
                f"Audio position {i} should have -100 label, got {combined_labels[1, i]}"
        
        # Check non-audio positions keep original labels
        assert combined_labels[0, 0] == 10, "First position should keep original label"
        assert combined_labels[0, 1] == 20, "Second position should keep original label"
        assert combined_labels[0, 17] == 40, "Position after audio should keep original label"
        
        print(f"  ✓ Output shape: {combined_embeds.shape}")
        print(f"  ✓ Labels shape: {combined_labels.shape}")
        print(f"  ✓ Audio positions (15 tokens) masked with -100")
        print(f"  ✓ Non-audio positions preserve original labels")
        
        return True
    
    def test_audio_at_beginning(self):
        """Test with audio placeholder at the start of sequence."""
        print("\n✓ Test 2: Audio placeholder at sequence beginning")
        
        batch_size = 2
        text_seq_len = 6
        num_audio_tokens = 10
        
        audio_embeds = torch.randn(batch_size, num_audio_tokens, self.llm_dim)
        text_embeds = torch.randn(batch_size, text_seq_len, self.llm_dim)
        
        # Audio at position 0
        input_ids = torch.tensor([
            [self.audio_token_id, 1, 2, 3, 4, 5],
            [self.audio_token_id, 6, 7, 8, 9, 10]
        ])
        
        labels = torch.tensor([
            [100, 10, 20, 30, 40, 50],
            [200, 60, 70, 80, 90, 100]
        ])
        
        combined_embeds, combined_labels = self.insert_func(
            audio_embeds, text_embeds, input_ids, labels, self.audio_token_id
        )
        
        expected_len = text_seq_len - 1 + num_audio_tokens
        assert combined_embeds.shape == (batch_size, expected_len, self.llm_dim), \
            f"Expected shape {(batch_size, expected_len, self.llm_dim)}, got {combined_embeds.shape}"
        
        # First 10 positions should be -100
        for i in range(num_audio_tokens):
            assert combined_labels[0, i] == -100, \
                f"Audio position {i} at beginning should have -100"
        
        # Check that text labels follow after audio
        assert combined_labels[0, num_audio_tokens] == 10, \
            "First text label should appear after audio"
        
        print(f"  ✓ Audio at beginning handled correctly")
        print(f"  ✓ Text labels follow after audio embeddings")
        
        return True
    
    def test_audio_at_end(self):
        """Test with audio placeholder at the end of sequence."""
        print("\n✓ Test 3: Audio placeholder at sequence end")
        
        batch_size = 2
        text_seq_len = 6
        num_audio_tokens = 10
        
        audio_embeds = torch.randn(batch_size, num_audio_tokens, self.llm_dim)
        text_embeds = torch.randn(batch_size, text_seq_len, self.llm_dim)
        
        # Audio at last position
        input_ids = torch.tensor([
            [1, 2, 3, 4, 5, self.audio_token_id],
            [6, 7, 8, 9, 10, self.audio_token_id]
        ])
        
        labels = torch.tensor([
            [10, 20, 30, 40, 50, 100],
            [60, 70, 80, 90, 100, 200]
        ])
        
        combined_embeds, combined_labels = self.insert_func(
            audio_embeds, text_embeds, input_ids, labels, self.audio_token_id
        )
        
        expected_len = text_seq_len - 1 + num_audio_tokens
        assert combined_embeds.shape == (batch_size, expected_len, self.llm_dim), \
            f"Expected shape {(batch_size, expected_len, self.llm_dim)}, got {combined_embeds.shape}"
        
        # Last 10 positions should be -100
        for i in range(expected_len - num_audio_tokens, expected_len):
            assert combined_labels[0, i] == -100, \
                f"Audio position {i} at end should have -100"
        
        # Check that text labels come before audio
        assert combined_labels[0, 0] == 10, "First text label preserved"
        assert combined_labels[0, 4] == 50, "Last text label before audio preserved"
        
        print(f"  ✓ Audio at end handled correctly")
        print(f"  ✓ Text labels preserved before audio")
        
        return True
    
    def test_embedding_values_preserved(self):
        """Test that text and audio embeddings are correctly preserved."""
        print("\n✓ Test 4: Embedding values preservation")
        
        batch_size = 1
        text_seq_len = 4
        num_audio_tokens = 3
        
        # Create embeddings with known values
        audio_embeds = torch.ones(batch_size, num_audio_tokens, self.llm_dim) * 100
        text_embeds = torch.ones(batch_size, text_seq_len, self.llm_dim) * 50
        
        # Audio at position 2
        input_ids = torch.tensor([[1, 2, self.audio_token_id, 3]])
        labels = torch.tensor([[10, 20, 30, 40]])
        
        combined_embeds, combined_labels = self.insert_func(
            audio_embeds, text_embeds, input_ids, labels, self.audio_token_id
        )
        
        # Check text embeddings before audio
        assert torch.allclose(combined_embeds[0, 0], text_embeds[0, 0]), \
            "Text embedding at position 0 should be preserved"
        assert torch.allclose(combined_embeds[0, 1], text_embeds[0, 1]), \
            "Text embedding at position 1 should be preserved"
        
        # Check audio embeddings
        for i in range(num_audio_tokens):
            assert torch.allclose(combined_embeds[0, 2 + i], audio_embeds[0, i]), \
                f"Audio embedding {i} should be preserved at position {2 + i}"
        
        # Check text embedding after audio
        assert torch.allclose(combined_embeds[0, 5], text_embeds[0, 3]), \
            "Text embedding after audio should be preserved"
        
        print(f"  ✓ Text embeddings preserved correctly")
        print(f"  ✓ Audio embeddings inserted correctly")
        print(f"  ✓ Embedding values match expected")
        
        return True
    
    def test_batch_consistency(self):
        """Test that batch processing is consistent."""
        print("\n✓ Test 5: Batch consistency")
        
        batch_size = 3
        text_seq_len = 7
        num_audio_tokens = 15
        
        audio_embeds = torch.randn(batch_size, num_audio_tokens, self.llm_dim)
        text_embeds = torch.randn(batch_size, text_seq_len, self.llm_dim)
        
        # Each sample has audio at position 3
        input_ids = torch.tensor([
            [1, 2, 3, self.audio_token_id, 4, 5, 6],
            [7, 8, 9, self.audio_token_id, 10, 11, 12],
            [13, 14, 15, self.audio_token_id, 16, 17, 18]
        ])
        
        labels = torch.tensor([
            [10, 20, 30, 40, 50, 60, 70],
            [80, 90, 100, 110, 120, 130, 140],
            [150, 160, 170, 180, 190, 200, 210]
        ])
        
        combined_embeds, combined_labels = self.insert_func(
            audio_embeds, text_embeds, input_ids, labels, self.audio_token_id
        )
        
        expected_len = text_seq_len - 1 + num_audio_tokens
        
        # All batch items should have same length
        assert combined_embeds.shape[0] == batch_size, \
            f"Batch size should be {batch_size}"
        assert combined_embeds.shape[1] == expected_len, \
            f"All sequences should have length {expected_len}"
        
        # Check each batch item has audio masked correctly
        for b in range(batch_size):
            audio_start = 3
            for i in range(audio_start, audio_start + num_audio_tokens):
                assert combined_labels[b, i] == -100, \
                    f"Batch {b}, position {i} should be -100"
        
        print(f"  ✓ All batch items have consistent length: {expected_len}")
        print(f"  ✓ Audio masking consistent across batch")
        
        return True
    
    def run_all_tests(self):
        """Run all tests and report results."""
        print("="*70)
        print("Running Audio Embedding Insertion Tests")
        print("="*70)
        
        tests = [
            ("Single Audio Token Per Sample", self.test_single_audio_token_per_sample),
            ("Audio at Beginning", self.test_audio_at_beginning),
            ("Audio at End", self.test_audio_at_end),
            ("Embedding Values Preservation", self.test_embedding_values_preserved),
            ("Batch Consistency", self.test_batch_consistency),
        ]
        
        passed = 0
        failed = 0
        
        for test_name, test_func in tests:
            try:
                result = test_func()
                if result:
                    passed += 1
            except AssertionError as e:
                print(f"  ✗ FAILED: {e}")
                failed += 1
            except Exception as e:
                print(f"  ✗ ERROR: {e}")
                failed += 1
        
        print("\n" + "="*70)
        print(f"Test Results: {passed}/{len(tests)} passed")
        if failed == 0:
            print("✅ All tests passed! Your implementation is correct.")
        else:
            print(f"❌ {failed} test(s) failed. Please review your implementation.")
        print("="*70)
        
        return failed == 0
if __name__=='__main__':
    torch.set_num_threads(1)
    assert AudioEmbeddingInsertionTests(AudioLLM.insert_audio_embeds).run_all_tests()
    a=torch.randn(2,3,4,requires_grad=True);t=torch.randn(2,4,4,requires_grad=True)
    ids=torch.tensor([[9,1,9,2],[1,2,3,4]]);labels=ids.clone()
    emb,lab=AudioLLM.insert_audio_embeds(a,t,ids,labels,9)
    assert emb.shape==(2,8,4) and (lab[1,4:]==-100).all()
    emb.sum().backward();assert a.grad[0].abs().sum()>0 and t.grad.abs().sum()>0
    mask=expand_mask(torch.ones_like(ids),ids,9,3)
    assert mask.shape==emb.shape[:2] and mask[1].sum()==4
    conv=AudioAdapter(4,6,hidden_dim=8,subsample_factor=4)
    x=torch.randn(2,11,4,requires_grad=True);y=conv(x)
    assert y.shape==(2,2,6);y.sum().backward();assert x.grad is not None
    Path('results').mkdir(exist_ok=True)
    Path('results/tests.json').write_text(json.dumps(dict(official_tests_passed=5,extra_checks='variable placeholders, padding, gradients, expanded mask, adapter subsampling passed'),indent=2))
    print('All official and extra tensor tests passed')
