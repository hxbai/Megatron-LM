# GTP sequence sharding with packed THD inputs

`tensor_parallel_num_sequence_shards` divides the GTP weight-rematerialization
group between sequence peers and independent batch peers. It must divide the
number of GTP weight shards. For TP1/GTP16, the largest value is 16.

The CLI multiplies the requested `context_parallel_size` by the sequence-shard
count before constructing `ModelParallelConfig`. For example, configured CP2
with 16 sequence shards produces runtime CP32. Code that constructs the model
config directly must supply that resolved runtime size.

Packed THD inputs support sequence sharding with static `dp_balanced` when either:

- Configured CP is 1; or
- All GTP weight shards are sequence shards, leaving no GTP batch-shard axis.

These layouts give each consecutive CP block the same packed samples. A layout
with both configured CP greater than 1 and remaining GTP batch shards does not
have that property in the current rank ordering and is rejected. Dynamic CP is
also rejected for sequence-sharded GTP.

For a 64K sequence, TP1/GTP16, configured CP2, and 16 sequence shards, a local
token capacity of 2048 corresponds to runtime CP32. When using fixed maximum
padding, adjust `max_seqlen_per_dp_cp_rank` to the intended local capacity:
increasing the sequence-shard count alone does not lower a fixed padding cap.

Sequence sharding changes activation distribution. It does not reduce the
full-weight gradient buffer allocated before GTP reduce-scatter, so it does not
by itself guarantee that a previously failing model will fit in GPU memory.

The layout tests exercise the existing packing scheduler and packed-microbatch
metadata, including identical samples on CP peers and no duplicated or missing
samples across independent batch peers. Distributed numerical and performance
validation is still required for each new training configuration.
