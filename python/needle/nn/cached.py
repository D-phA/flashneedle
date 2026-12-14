"""incremental (kv-cached) execution for needle's Transformer.

mixed into nn.Transformer. validates a step, replays it from a captured cuda graph when it can,
and otherwise runs the model's own layers once over the new tokens (_forward_cached_body)."""
import numpy as np

from needle.autograd import Tensor


class CachedTransformer:
    def create_cache(self, batch_size, *, max_seq_len=None, layout="contiguous",
                     precision=None, page_size=16, num_pages=None,
                     quantization=None, group_size=64):
        """Allocate inference state. Reset after changing model weights."""
        from needle.kv_cache import KVCache, TransformerCache
        if not self.layers.modules:
            raise ValueError("cached Transformer requires at least one layer")
        limit = self.position_embedding.num_embeddings
        cap = limit if max_seq_len is None else max_seq_len
        if cap > limit:
            raise ValueError("cache capacity exceeds learned position embedding table")
        caches = []
        for layer in self.layers.modules:
            a = layer.attention
            if not a.attn.causal:
                raise ValueError("incremental Transformer requires causal attention")
            caches.append(KVCache(batch_size,a.num_head,a.dim_head,cap,
                device=a.q_projection.weight.device,
                precision=a.attn.attention_precision if precision is None else precision,
                layout=layout,page_size=page_size,num_pages=num_pages,
                quantization=quantization,group_size=group_size))
        return TransformerCache(self,caches)

    def forward_cached(self, x, cache, *, append_lengths=None, kernel=None, num_splits=1):
        """Process only new embeddings, returning (new hidden states, cache).

        Requires eval() and no_grad(). Padded new tokens are ignored and their
        outputs zeroed; valid tokens in each slot occupy the leading rows.
        This is incremental model execution, not a tokenizer/sampling server.
        """
        from needle.autograd import is_grad_enabled
        from needle.kv_cache import TransformerCache, _integer
        if self.training or is_grad_enabled():
            raise RuntimeError("forward_cached requires model.eval() and needle.no_grad()")
        if not isinstance(cache,TransformerCache) or cache.model is not self:
            raise ValueError("Transformer cache belongs to another model")
        if len(x.shape)!=3:
            raise ValueError("expected rank-three Transformer input")
        x = x if self.batch_first else x.transpose((0,1))
        b,t,f = x.shape
        old = cache.lengths
        if b!=len(old) or t<1 or f!=self.position_embedding.embedding_dim:
            raise ValueError("cached input dimensions do not match model/cache")
        lengths = cache.layers[0]._lengths(append_lengths,t)
        if any(n>t for n in lengths):
            raise ValueError("append length exceeds input tokens")
        splits = _integer(num_splits,"num_splits")
        if splits>128:
            raise ValueError("num_splits must be <=128")
        kernels = [layer.attention.attn.attention_kernel if kernel is None else kernel
                   for layer in self.layers.modules]
        for native,implementation in zip(cache.layers,kernels):
            if native.device!=x.device:
                raise ValueError("cached input device mismatch")
            native.validate_append(lengths)
            native.validate_kernel(implementation)
        # NEEDLE_DECODE_GRAPH=replay (default): replay a captured one-token step.
        # failed capture changes nothing, that key just runs eagerly from then on
        from needle import decode_graph
        if decode_graph.mode()=="replay" and decode_graph.eligible(self,cache,x,lengths,splits):
            key=decode_graph.graph_key(x,kernels,splits)
            graph=cache.decode_graphs.get(key)
            if graph is not None and graph is not decode_graph.FAILED and not graph.current():
                graph.release(); graph=None
            if graph is None:
                graph=cache.decode_graphs[key]=decode_graph.capture_or_fail(self,cache,tuple(x.shape),kernels,splits)
            if graph is not decode_graph.FAILED:
                x=graph.run(x)
                cache.last_decode_path="graph"
                return (x if self.batch_first else x.transpose((0,1))),cache
        positions = np.zeros((b,t),dtype=np.float32)
        mask = np.zeros((b,t,1),dtype=np.float32)
        for i,n in enumerate(lengths):
            positions[i,:n]=np.arange(old[i],old[i]+n)
            mask[i,:n]=1
        ids = Tensor(positions,device=x.device,requires_grad=False)
        valid = Tensor(mask,device=x.device,requires_grad=False)
        x=self._forward_cached_body(x,cache,lengths,ids,valid,kernels,splits)
        cache.last_decode_path="eager"
        return (x if self.batch_first else x.transpose((0,1))),cache
