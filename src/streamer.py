"""Incremental log-mel, subsampling, chunked Conformer and RNN-T.
All mutable data lives in the explicitly passed state.
"""
import torch
import torch.nn.functional as F


class Streamer:
    def __init__(self, model, chunk: int, left: int):
        assert chunk >= 1 and 1 <= left <= 1000
        self.m, self.chunk, self.left = model, chunk, left

    def init_state(self):
        p = next(self.m.parameters())
        d = self.m.encoder.layers[0].norm_out.normalized_shape[0]
        return dict(audio=p.new_zeros(0), sub1=p.new_zeros(64, 2),
                    sub2=p.new_zeros(d, 2), frames=p.new_zeros(0, d),
                    pos=0,
                    kv=[None] * len(self.m.encoder.layers),
                    conv=[None] * len(self.m.encoder.layers), dec=None)

    def _subsample(self, inputs, key, conv, state, final=False):
        buf = torch.cat((state[key], inputs), -1)
        # Two right padding values at EOS; emitted outputs are exactly ceil(N/2).
        if final:
            buf = F.pad(buf, (0, 2))
        count = max(0, (buf.size(-1) - 5) // 2 + 1)
        if count:
            y = F.relu(F.conv1d(buf[None], conv.weight, conv.bias, stride=2))[0]
            buf = buf[:, 2 * count:]
        else:
            y = buf.new_zeros(conv.out_channels, 0)
        state[key] = buf
        return y

    def _chunk(self, x, state):
        n = x.size(0)
        x = x[None]
        pos = torch.arange(state['pos'], state['pos'] + n, device=x.device)
        pad = torch.zeros(1, n, dtype=torch.bool, device=x.device)
        for i, layer in enumerate(self.m.encoder.layers):
            x = x + .5 * layer.feed_forward1(layer.norm_feed_forward1(x))
            q, k, v = layer.self_attn.qkv(layer.norm_self_att(x), pos)
            if state['kv'][i] is not None:
                pk, pv = state['kv'][i]
                k, v = torch.cat((pk, k), 2), torch.cat((pv, v), 2)
            state['kv'][i] = (k[:, :, -self.left:].clone(), v[:, :, -self.left:].clone())
            mask = torch.ones(1, n, k.size(2), dtype=torch.bool, device=x.device)
            x = x + layer.self_attn.attend(q, k, v, mask)
            c = layer.conv.pre(layer.norm_conv(x), pad)
            conv = layer.conv.depthwise_conv
            radius = conv.kernel_size[0] // 2
            prev = state['conv'][i]
            if prev is None:
                prev = c.new_zeros(1, c.size(1), radius)
            history = torch.cat((prev, c), -1)
            state['conv'][i] = history[..., -radius:].clone() if radius else history[..., :0].clone()
            y = F.conv1d(F.pad(history, (0, radius)), conv.weight, conv.bias, groups=conv.groups)
            x = x + layer.conv.post(y)
            x = x + .5 * layer.feed_forward2(layer.norm_feed_forward2(x))
            x = layer.norm_out(x)
        state['pos'] += n
        return self.m.encoder.out_proj(x)[0]

    def _emit(self, state, final=False):
        frames, outputs = state['frames'], []
        while len(frames) >= self.chunk or (final and len(frames)):
            n = min(self.chunk, len(frames))
            outputs.append(self._chunk(frames[:n], state))
            frames = frames[n:]
        state['frames'] = frames.clone()
        enc = torch.cat(outputs) if outputs else frames.new_zeros(0, self.m.encoder.out_proj.out_features)
        tokens = []
        if len(enc):
            decoded, state['dec'] = self.m.rnnt.greedy(enc[None], torch.tensor([len(enc)], device=enc.device), state['dec'])
            tokens = decoded[0][0]
        return tokens, enc, state

    @torch.no_grad()
    def step(self, audio, state):
        audio = audio.to(state['audio'])
        buf = torch.cat((state['audio'], audio))
        n = max(0, (len(buf) - 320) // 160 + 1)
        if n:
            mel = self.m.features.mel(buf[None, :160 * (n - 1) + 320]).clamp(1e-9, 1e9).log()[0]
            s1 = self._subsample(mel, 'sub1', self.m.encoder.pre_encode.conv[0], state)
            s2 = self._subsample(s1, 'sub2', self.m.encoder.pre_encode.conv[2], state)
            state['frames'] = torch.cat((state['frames'], s2.T))
        state['audio'] = buf[160 * n:].clone()
        return self._emit(state)

    @torch.no_grad()
    def flush(self, state):
        s1 = self._subsample(state['sub1'].new_zeros(64, 0), 'sub1', self.m.encoder.pre_encode.conv[0], state, True)
        s2 = self._subsample(s1, 'sub2', self.m.encoder.pre_encode.conv[2], state, True)
        state['frames'] = torch.cat((state['frames'], s2.T))
        tokens, enc, _ = self._emit(state, True)
        return tokens, enc, self.init_state()
