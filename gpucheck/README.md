# GPU checks

These compare models on an NVIDIA GPU with the same models on the CPU, and time both.
They need Julia 1.12 or later and a CUDA GPU.

```sh
cd gpucheck
julia setup.jl
julia --project=cts-gpu arrays.jl | tee arrays.log
julia --project=cts-gpu reactant.jl | tee reactant.log
```

`arrays.jl` runs `CuArray`s with Mooncake and Enzyme gradients, and `reactant.jl` runs models that Reactant compiles.
Each line says `ok`, `WRONG` or `ERROR`, or gives times in microseconds.
Without a GPU, `REACTANT_BACKEND=cpu` runs the second one on the CPU.
Please send back both logs.
