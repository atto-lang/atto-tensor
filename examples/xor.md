# Training XOR in Atto

The example uses two inputs, eight squared hidden units, one output and 33
trainable parameters. A column of ones supplies the hidden biases.
The training loop does four full-batch SGD updates at a rate of 0.125.
The reverse pass calls the matrix-product pullback, differentiates the
square and computes the first layer's weight gradient. The input samples
are constants. No host code computes the updates.

Build the three source fragments as one compilation unit from the repository
root using the Rust browser compiler pinned in the FP64 workflow.

```sh
cat src/fp64_dense.atto examples/xor_sgd.atto examples/xor_main.atto > /tmp/train.atto
attoc /tmp/train.atto -o /tmp/train.wasm
node -e 'const m = new WebAssembly.Module(require("fs").readFileSync("/tmp/train.wasm")); console.log(new WebAssembly.Instance(m).exports.main())'
```

The Atto entry returns 42 when all four predictions classify correctly
and mean squared error is below 0.005. The first 264 history cells contain
the gradients and updated parameters in epoch order. The last four hold
the final predictions. Run `node tests/fp64-dense.mjs /path/to/attoc`
to compare both seeds to the independent reference.

## Storage and limits

- The matrix kernels import `core.fp64_storage`. They borrow the inputs
  and write only within a disjoint caller-owned destination. A shape
  failure returns false before the first write. Compact inputs require
  exact lengths. Physical storage is limited to 2,147,483,647 bytes.
- Row offsets and strides count elements, before optional transposition.
  A zero input stride broadcasts a row. Writable rows may never overlap.
  Zero inner dimensions yield positive zero. Empty outputs perform no writes.
- The separate `src/fp64_arena.atto` imports `alloc.arena` for placement
  within an existing buffer. The caller supplies storage and tracks the
  cursor. The helper does not obtain a heap, grow the buffer or manage frees.
- The application creates its own working arrays. No `std` unit is needed.
  The fixed model has an explicit reverse pass. Freestanding targets
  require their own storage provider.

## Compact tensor indexing

The same borrowed kernels support runtime shapes and coordinates.
`fp64_numel(shape)` counts FP64 cells. An empty shape describes one
scalar. Any zero extent gives zero cells after all axes have been checked.
As in the CPU descriptor reference, rank is limited to 32. Each extent is
between 0 and 2147483647, with at most 268435455 cells overall.

`fp64_row_major_index(shape, coords, length)` takes a zero-based coordinate
per axis and requires the exact backing length. The rightmost coordinate
changes fastest. Both functions return -1 for invalid input. Never use that
sentinel as an address. A zero-cell tensor has no valid coordinates.

`fp64_set_at(shape, coords, borrow! cells, value)` returns false without a
write for an invalid address or a nonfinite value. It borrows existing
storage exclusively. Counting, indexing and writing take linear time in
the rank and use constant extra space.

## Hosted test targets

Run the same generated Atto programs through the three emitters pinned in
the FP64 workflow. The LLVM array driver uses the Rust checked frontend.
The JavaScript target is the module emitted by attoc. Each test checks
the gradients, weight updates, returned parameters and predictions.

```sh
node tests/fp64-dense.mjs /path/to/attoc wasm
node tests/fp64-dense.mjs /path/to/attoc esm
node tests/fp64-dense.mjs /path/to/atto-llvm-array llvm
```

The LLVM tests compile each emitted IR file with Clang at both -O0 and
-O2, calling the entry twice per executable to check per-call isolation.
